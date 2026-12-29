from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

import torch

from cfd_pinn.data.simulations import Simulation
from cfd_pinn.normalizer import Normalizer
from cfd_pinn.physics.rbc_equations import transport_coefficients
from cfd_pinn.physics.boundary_conditions import (
    Boundary, BoundaryBatch, BoundaryConditions, FunctionCondition, PeriodicCondition, ValueCondition,
)


@dataclass
class SimulationBatch:
    simulation_ids: list[int]
    inputs: torch.Tensor
    targets: torch.Tensor
    energy: torch.Tensor
    boundaries: list[BoundaryBatch]
    coefficients: tuple[torch.Tensor, torch.Tensor]

    def to(self, device) -> None:
        nu, kappa = self.coefficients
        self.coefficients = nu.to(device), kappa.to(device)
        self.inputs = self.inputs.to(device)
        self.targets = self.targets.to(device)
        self.energy = self.energy.to(device)

        for frame in self.boundaries:
            frame.to(device)


def prepare_batches(
    simulations: Sequence[Simulation],
    simulations_per_batch: int = 1,
    *,
    normalizer: Normalizer,
    include_bc: bool = True,
) -> list[SimulationBatch]:
    if not simulations:
        raise ValueError("At least one simulation is required")
    if type(simulations_per_batch) is not int or simulations_per_batch < 1:
        raise ValueError("simulations_per_batch must be a positive integer")

    first = simulations[0]
    for sim in simulations:
        if sim.input_names != first.input_names or sim.field_names != first.field_names:
            raise ValueError("All simulations must use the same input and field order")
        if sim.fields.shape != first.fields.shape:
            raise ValueError("All simulations must have the same number of frames and points")
        if include_bc and len(sim.boundaries) != len(first.boundaries):
            raise ValueError("Boundary frames must match all simulation frames")

    return [
        _combine_simulations(simulations[start:start + simulations_per_batch], normalizer, include_bc)
        for start in range(0, len(simulations), simulations_per_batch)
    ]


def _combine_simulations(group, normalizer, include_bc):
    first = group[0]
    frames, points, fields = first.fields.shape
    shape = (frames, len(group), points)
    inputs = first.grid.new_empty(*shape, len(first.input_names))
    targets = first.fields.new_empty(*shape, fields)

    for i, sim in enumerate(group):
        sim.inputs(out=inputs[:, i])
        for target, values in zip(targets[:, i], sim.fields, strict=True):
            target.copy_(normalizer.transform("fields", values))

    pr = inputs.new_tensor([sim.parameters["Pr"] for sim in group])
    ra = inputs.new_tensor([sim.parameters["Ra"] for sim in group])
    nu, kappa = transport_coefficients(pr, ra)

    boundaries = []
    if include_bc and first.boundaries:
        by_frame = list(zip(*(sim.boundaries for sim in group), strict=True))
        boundaries = _prepare_boundaries(by_frame, group)

    return SimulationBatch(
        simulation_ids=[sim.id for sim in group],
        inputs=inputs.flatten(1, 2),
        targets=targets.flatten(1, 2),
        energy=targets.square().mean(dim=(0, 2)).clamp_min(1e-12),
        boundaries=boundaries,
        coefficients=(nu.repeat_interleave(points), kappa.repeat_interleave(points)),
    )


def _prepare_boundaries(frames: Sequence[Sequence[BoundaryConditions]], group=None) -> list[BoundaryBatch]:
    """Pack each frame independently, allowing boundary point counts to change."""
    if not frames or not frames[0]:
        raise ValueError("Boundary frames must contain at least one simulation")

    first = frames[0][0]
    batches = []
    for index, simulations in enumerate(frames):
        if len(simulations) != len(frames[0]):
            raise ValueError(f"Frame {index}: expected {len(frames[0])} simulations")

        batch = BoundaryBatch(first.fields, first.axes, len(simulations))
        groups = defaultdict(list)

        for simulation, boundaries in enumerate(simulations):
            location = f"Frame {index}, simulation {simulation}"
            sim = group[simulation] if group is not None else None
            _validate_boundaries(boundaries, batch, location, sim)

            walls = defaultdict(list)
            for condition in boundaries.conditions:
                if type(condition) in (ValueCondition, FunctionCondition):
                    walls[condition.boundary].append(condition)
                elif type(condition) is PeriodicCondition:
                    pair = (condition.coordinates, condition.paired_coordinates)
                    groups["periodic"].append((simulation, pair, [condition]))
                else:
                    batch.separate_conditions.append((simulation, deepcopy(condition)))

            for side, conditions in walls.items():
                points = conditions[0].coordinates
                if any(not torch.equal(points, bc.coordinates) for bc in conditions[1:]):
                    raise ValueError(f"{location}: conditions on the same boundary must use identical points")
                groups[side].append((simulation, (points,), conditions))

        for key in (*Boundary, "periodic"):
            if key in groups:
                batch.coordinates[key], batch.conditions[key] = _pack_group(groups[key])

        batches.append(batch)

    return batches


def _pack_group(group):
    """Pack one forward pass. Conditions on the same points share a row range."""
    points = []
    entries = []
    offset = 0

    for simulation, tensors, conditions in group:
        points.extend(tensors)
        rows = slice(offset, offset + sum(map(len, tensors)))
        offset = rows.stop
        for condition in conditions:
            entries.append((simulation, rows, condition))

    return torch.cat(points).detach(), entries


def _validate_boundaries(boundaries, batch, location, sim):
    if not boundaries.conditions or boundaries.fields != batch.fields or boundaries.axes != batch.axes:
        raise ValueError(f"{location}: expected nonempty conditions with matching fields and axes")

    if sim is not None:
        if boundaries.axes != sim.input_names or boundaries.fields != sim.field_names:
            raise ValueError(f"{location}: boundary columns differ from simulation")
        params = sim.grid.new_tensor(list(sim.parameters.values()))

    for index, condition in enumerate(boundaries.conditions):
        context = f"{location}, condition {index}"
        if condition.fields != batch.fields or condition.axes != batch.axes:
            raise ValueError(f"{context}: condition fields and axes must match")

        coordinates = [condition.coordinates]
        if isinstance(condition, PeriodicCondition):
            if condition.coordinates.shape != condition.paired_coordinates.shape:
                raise ValueError(f"{context}: periodic coordinates must have matching shapes")
            coordinates.append(condition.paired_coordinates)

        for points in coordinates:
            if points.ndim != 2 or points.shape[1] != len(batch.axes) or len(points) == 0:
                raise ValueError(f"{context}: boundary coordinates must be nonempty and match the axes")
            if points.device.type != "cpu":
                raise ValueError(f"{context}: prepare boundaries before transferring them to GPU")
            if sim is not None and not torch.equal(points[:, len(sim.axes):], params.expand(len(points), -1)):
                raise ValueError(f"{context}: boundary parameters differ from simulation")
