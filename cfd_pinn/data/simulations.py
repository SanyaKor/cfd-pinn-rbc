from collections.abc import Sequence
from itertools import count

import numpy as np
import torch

from cfd_pinn.physics.boundary_conditions import BoundaryConditions, PeriodicCondition


class Simulation:

    _id_counter = count(1)

    def __init__(
        self,
        *,
        axes: tuple[str, ...],
        field_names: tuple[str, ...],
        parameters: dict[str, float],
        coords: Sequence[np.ndarray],
        fields: Sequence[np.ndarray],
        boundaries: Sequence[BoundaryConditions] = (),
    ):
        if len(coords) == 0:
            raise ValueError("Simulation must contain at least one snapshot")
        if len(coords) != len(fields):
            raise ValueError("coords and fields must have the same number of snapshots")

        self.axes = tuple(axes)
        self.field_names = tuple(field_names)
        self.parameters = dict(parameters)
        self.input_names = self.axes + tuple(self.parameters)

        if any(frame.ndim != 2 or frame.shape[1] != len(self.field_names) for frame in fields):
            raise ValueError(f"Expected fields {self.field_names}")

        self.fields = [torch.as_tensor(frame, dtype=torch.get_default_dtype()) for frame in fields]
        self.coords = [self._with_parameters(torch.as_tensor(frame, dtype=torch.get_default_dtype())) for frame in coords]


        self.boundaries = list(boundaries)
        if self.boundaries and len(self.boundaries) != len(self.coords):
            raise ValueError("Expected one set of boundary conditions per frame")

        for frame in self.boundaries:
            if frame.fields != self.field_names or frame.axes not in (self.axes, self.input_names):
                raise ValueError("Boundary fields or axes differ from the simulation")

            frame.axes = self.input_names
            for condition in frame.conditions:
                condition.axes = self.input_names
                condition.coordinates = self._with_parameters(condition.coordinates)
                if isinstance(condition, PeriodicCondition):
                    condition.paired_coordinates = self._with_parameters(condition.paired_coordinates)

        self.id = next(self._id_counter)

    def _with_parameters(self, coords):
        if coords.shape[1] == len(self.input_names):
            return coords
        if coords.shape[1] != len(self.axes):
            raise ValueError("Invalid coordinate columns")
        params = coords.new_tensor(list(self.parameters.values())).expand(len(coords), -1)
        return torch.cat((coords, params), dim=1)

    def to(self, device) -> None:
        self.coords = [tensor.to(device) for tensor in self.coords]
        self.fields = [tensor.to(device) for tensor in self.fields]
        self.fields_normalized = [tensor.to(device) for tensor in self.fields_normalized]

        for frame in self.boundaries:
            for condition in frame.conditions:
                condition.coordinates = condition.coordinates.to(device)
                if isinstance(condition, PeriodicCondition):
                    condition.paired_coordinates = condition.paired_coordinates.to(device)
