"""Boundary conditions with explicit value and derivative calculations."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch

from cfd_pinn.physics.cache_grad import CacheGrad


class Boundary(Enum):
    TOP = 1
    BOTTOM = 2
    LEFT = 3
    RIGHT = 4
    CAR = 5


def _predict(network, points, fields, axes, *, needs_derivatives=False):
    """Run one forward and share its derivative cache across all selected rows."""
    if points.ndim != 2 or points.shape[1] != len(axes) or len(points) == 0:
        raise ValueError(f"Expected nonempty coordinates with columns {axes}")

    if needs_derivatives and torch.is_inference_mode_enabled():
        raise RuntimeError("Boundary derivatives require autograd. Use no_grad instead of inference_mode.")
    coords = points.detach().requires_grad_(True) if needs_derivatives else points
    prediction = network.predict_physical(coords)
    if prediction.shape != (len(coords), len(fields)):
        raise ValueError(f"Expected network output with columns {fields}")

    derivatives = None
    if needs_derivatives:
        derivatives = CacheGrad(fields=fields, axes=axes)
        derivatives.bind(coords, prediction)

    return prediction, derivatives


@dataclass(kw_only=True)
class BoundaryCondition(ABC):
    fields: tuple[str, ...]  # Network output columns.
    axes: tuple[str, ...]    # Coordinate columns.
    boundary: Boundary
    coordinates: torch.Tensor

    def __post_init__(self):
        for names in (self.fields, self.axes):
            if not names or any(not isinstance(name, str) or not name for name in names):
                raise ValueError("Fields and axes must contain nonempty names")
            if len(set(names)) != len(names):
                raise ValueError("Fields and axes must contain unique names")

    @abstractmethod
    def residual(self, network: torch.nn.Module) -> torch.Tensor:
        """Compute one residual row per boundary point."""

    def loss(self, network: torch.nn.Module) -> torch.Tensor:
        return self.loss_from_residual(self.residual(network))

    def loss_from_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """Use the same validation and reduction for individual and batched calls."""
        if not isinstance(residual, torch.Tensor) or residual.ndim == 0 or residual.numel() == 0:
            raise ValueError("Residual must be a nonempty tensor with one row per point")

        if residual.shape[0] != len(self.coordinates):
            raise ValueError("Residual must have one row per point")

        return residual.square().mean()


@dataclass(kw_only=True)
class ValueCondition(BoundaryCondition):
    needs_derivatives = False
    field: str
    value: float

    def residual(self, network: torch.nn.Module) -> torch.Tensor:
        prediction, _ = _predict(network, self.coordinates, self.fields, self.axes)
        return self.function(prediction, None)

    def function(self, prediction, derivatives):
        return prediction[:, self.fields.index(self.field)] - self.value


@dataclass(kw_only=True)
class FunctionCondition(BoundaryCondition):
    needs_derivatives = True
    # Return residuals, not target values. Read values from prediction directly.
    function: Callable[[torch.Tensor, CacheGrad], torch.Tensor]

    @torch.enable_grad()
    def residual(self, network: torch.nn.Module) -> torch.Tensor:
        prediction, derivatives = _predict(
            network, self.coordinates, self.fields, self.axes, needs_derivatives=True
        )
        return self.function(prediction, derivatives)


@dataclass(kw_only=True)
class PeriodicCondition(BoundaryCondition):
    """Match row-aligned points; the caller supplies the pairing.

    derivative_orders=((),) matches values only; ((), ("x",)) also matches
    first x derivatives. Loss averages over points, fields and orders.
    """

    paired_boundary: Boundary
    paired_coordinates: torch.Tensor
    periodic_fields: tuple[str, ...]
    derivative_orders: tuple[tuple[str, ...], ...] = ((),)

    def __post_init__(self):
        super().__post_init__()

        if not self.periodic_fields or not self.derivative_orders:
            raise ValueError("Select at least one periodic field and derivative order")

        if self.coordinates.shape != self.paired_coordinates.shape:
            raise ValueError("Periodic coordinates must have matching shapes and paired rows")

    @property
    def needs_derivatives(self):
        return any(self.derivative_orders)

    @torch.enable_grad()
    def residual(self, network: torch.nn.Module) -> torch.Tensor:
        points = torch.cat((self.coordinates, self.paired_coordinates))
        prediction, derivatives = _predict(
            network, points, self.fields, self.axes, needs_derivatives=self.needs_derivatives
        )
        return self.function(prediction, derivatives)

    def function(self, prediction, derivatives):
        """Each pair occupies consecutive rows: first the left side, then the right."""
        residuals = []
        for field in self.periodic_fields:
            column = self.fields.index(field)
            for order in self.derivative_orders:
                values = derivatives.get(field, order) if order else prediction[:, column]
                left, right = values.chunk(2)
                residuals.append(left - right)

        return torch.stack(residuals, dim=1)


def compute_boundary_loss(network: torch.nn.Module, conditions: Sequence[BoundaryCondition]) -> torch.Tensor:
    if not conditions:
        raise ValueError("At least one boundary condition is required")
    losses = [condition.loss(network) for condition in conditions]
    return torch.stack(losses).sum()


@dataclass(kw_only=True)
class BoundaryConditions:
    """Create and collect conditions with a shared field and axis layout."""

    fields: tuple[str, ...]
    axes: tuple[str, ...]
    conditions: list[BoundaryCondition] = field(default_factory=list, init=False)

    def add(self, condition_type: type[BoundaryCondition], **kwargs) -> BoundaryCondition:
        condition = condition_type(fields=self.fields, axes=self.axes, **kwargs)
        self.conditions.append(condition)
        return condition

    def add_many(self, conditions: Sequence[tuple[type[BoundaryCondition], dict]]) -> list[BoundaryCondition]:
        """Append (condition class, parameters) pairs with the shared layout."""
        created = [
            condition_type(fields=self.fields, axes=self.axes, **parameters)
            for condition_type, parameters in conditions
        ]
        self.conditions.extend(created)
        return created

    def loss(self, network: torch.nn.Module) -> torch.Tensor:
        return compute_boundary_loss(network, self.conditions)


BoundaryGroup = Boundary | Literal["periodic"]
ConditionRows = tuple[int, slice, ValueCondition | FunctionCondition | PeriodicCondition]


@dataclass
class BoundaryBatch:
    """One forward per side, plus one shared forward for all periodic pairs."""

    fields: tuple[str, ...]
    axes: tuple[str, ...]
    simulation_count: int
    coordinates: dict[BoundaryGroup, torch.Tensor] = field(default_factory=dict)
    # Each entry selects one simulation's rows from a shared prediction.
    conditions: dict[BoundaryGroup, list[ConditionRows]] = field(default_factory=dict)
    separate_conditions: list[tuple[int, BoundaryCondition]] = field(default_factory=list)

    def to(self, device) -> None:
        # Standard conditions are shared with the source simulations.
        self.coordinates = {group: points.to(device) for group, points in self.coordinates.items()}

        for _, condition in self.separate_conditions:
            condition.coordinates = condition.coordinates.to(device)
            if isinstance(condition, PeriodicCondition):
                condition.paired_coordinates = condition.paired_coordinates.to(device)


def compute_batched_boundary_loss(network, frame: BoundaryBatch) -> torch.Tensor:
    """Evaluate independent rows together and sum condition losses per simulation."""
    losses = [[] for _ in range(frame.simulation_count)]

    for group, points in frame.coordinates.items():
        conditions = frame.conditions[group]
        needs_derivatives = any(bc.needs_derivatives for _, _, bc in conditions)
        with torch.set_grad_enabled(torch.is_grad_enabled() or needs_derivatives):
            prediction, derivatives = _predict(
                network, points, frame.fields, frame.axes,
                needs_derivatives=needs_derivatives,
            )
            for simulation, rows, condition in conditions:
                selected = derivatives.for_rows(rows) if derivatives is not None else None
                residual = condition.function(prediction[rows], selected)
                losses[simulation].append(condition.loss_from_residual(residual))

    for simulation, condition in frame.separate_conditions:
        losses[simulation].append(condition.loss(network))

    return torch.stack([torch.stack(values).sum() for values in losses])
