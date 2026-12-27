from dataclasses import dataclass, field
from itertools import count

import torch

from cfd_pinn.physics.boundary_conditions import BoundaryConditions


_ids = count(1)


@dataclass(kw_only=True)
class Simulation:
    """One trajectory on a fixed grid. Grid columns are always x, y."""

    grid: torch.Tensor     # [points, 2]
    time: torch.Tensor     # [frames]
    fields: torch.Tensor   # [frames, points, fields]
    parameters: dict[str, float]
    field_names: tuple[str, ...]
    axes: tuple[str, ...] = ("x", "y", "t")
    boundaries: list[BoundaryConditions] = field(default_factory=list)
    time_bounds: tuple[float, float] | None = None
    id: int = field(default_factory=lambda: next(_ids))

    def __post_init__(self):
        if sorted(self.axes) != ["t", "x", "y"]:
            raise ValueError("Expected x, y and t axes")
        if self.grid.ndim != 2 or self.grid.shape[1] != 2 or not len(self.grid):
            raise ValueError("Expected a nonempty grid of (x, y) points")
        if self.time.ndim != 1 or not len(self.time):
            raise ValueError("Expected at least one timestamp")
        if self.fields.shape != (len(self.time), len(self.grid), len(self.field_names)):
            raise ValueError("Expected fields with shape [frames, points, fields]")
        if self.boundaries and len(self.boundaries) != len(self.time):
            raise ValueError("Expected one set of boundary conditions per frame")

    @property
    def input_names(self):
        return self.axes + tuple(self.parameters)

    def inputs(self, *, out=None):
        """Expand the grid and times once, optionally straight into a batch."""
        columns = {"x": self.grid[:, 0], "y": self.grid[:, 1], "t": self.time[:, None]}
        columns.update({name: self.grid.new_tensor(value) for name, value in self.parameters.items()})
        values = torch.broadcast_tensors(*(columns[name] for name in self.input_names))
        return torch.stack(values, dim=-1, out=out)
