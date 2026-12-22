from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass

import torch

from cfd_pinn.data.simulations import Simulation
from cfd_pinn.physics.rbc_equations import transport_coefficients
from cfd_pinn.physics.boundary_conditions import (
    Boundary, BoundaryBatch, BoundaryConditions,
    FunctionCondition, PeriodicCondition, ValueCondition,
)


@dataclass
class SimulationBatch:
    simulation_ids: list[int]
    points_per_frame: int
    coords: list[torch.Tensor]
    targets: list[torch.Tensor]
    boundaries: list[BoundaryBatch]
    coefficients: tuple[torch.Tensor, torch.Tensor]

    def to(self, device) -> None:
        nu, kappa = self.coefficients
        self.coefficients = nu.to(device), kappa.to(device)
        self.coords = [tensor.to(device) for tensor in self.coords]
        self.targets = [tensor.to(device) for tensor in self.targets]
        for frame in self.boundaries:
            frame.to(device)


def prepare_batches(simulations: Sequence[Simulation], simulations_per_batch: int = 1) -> list[SimulationBatch]:

    if not simulations:
        raise ValueError("At least one simulation is required")

    if (
        isinstance(simulations_per_batch, bool)
        or not isinstance(simulations_per_batch, int)
        or simulations_per_batch < 1
    ):
        raise ValueError("simulations_per_batch must be a positive integer")

    _validate_simulations(simulations)

    batches = []
    for start in range(0, len(simulations), simulations_per_batch):
        group = simulations[start:start + simulations_per_batch]
        batches.append(_combine_simulations(group))
    return batches


def _combine_simulations(group: Sequence[Simulation]) -> SimulationBatch:

    n_frames = len(group[0].coords)
    reference = group[0].coords[0]
    points = len(reference)
    pr = reference.new_tensor([sim.parameters["Pr"] for sim in group])
    ra = reference.new_tensor([sim.parameters["Ra"] for sim in group])
    nu, kappa = transport_coefficients(pr, ra)

    boundaries = list(zip(*(sim.boundaries for sim in group), strict=True))
    return SimulationBatch(
        boundaries=_prepare_boundaries(boundaries) if boundaries else [],
        simulation_ids=[sim.id for sim in group],
        points_per_frame=points,
        coords=[torch.cat([sim.coords[i] for sim in group]) for i in range(n_frames)],
        targets=[torch.cat([sim.fields_normalized[i] for sim in group]) for i in range(n_frames)],
        coefficients=(nu.repeat_interleave(points), kappa.repeat_interleave(points)),
    )


def _validate_simulations(simulations: Sequence[Simulation]) -> None:

    n_frames = len(simulations[0].coords)
    if n_frames == 0:
        raise ValueError("Simulations must contain frames")

    n_points = len(simulations[0].coords[0])

    if n_points == 0:
        raise ValueError("Frames must contain points")

    first = simulations[0]
    for sim in simulations:
        if sim.input_names != first.input_names or sim.field_names != first.field_names:
            raise ValueError("All simulations must use the same input and field order")
        if bool(sim.boundaries) != bool(first.boundaries) or (sim.boundaries and len(sim.boundaries) != n_frames):
            raise ValueError("Boundary frames must match all simulation frames")
        for values in (sim.coords, sim.fields_normalized):
            if len(values) != n_frames:
                raise ValueError("All simulations must have the same number of frames")
            if any(len(tensor) != n_points for tensor in values):
                raise ValueError("All frames must have the same number of points")

            if any(tensor.device.type != "cpu" for tensor in values):
                raise ValueError("Prepare batches before transferring simulations to GPU")


def _prepare_boundaries(frames: Sequence[Sequence[BoundaryConditions]]) -> list[BoundaryBatch]:
    """Pack points by boundary; reuse the first frame's row ranges."""
    if not frames or not frames[0]:
        raise ValueError("Boundary frames must contain at least one simulation")

    fields, axes = frames[0][0].fields, frames[0][0].axes
    batches, rows, offsets = [], {}, {}
    reference_layout = None

    for frame_index, simulations in enumerate(frames):
        layout = _boundary_layout(simulations, fields, axes, frame_index)
        if reference_layout is not None and layout != reference_layout:
            raise ValueError(f"Frame {frame_index}: boundary layout and point count must stay fixed across frames")
        reference_layout = layout

        batch = BoundaryBatch(fields, axes, len(simulations), {}, {}, [])
        points, seen = {}, {}
        periodic_points = []
        periodic_offset = 0
        # Device transfers must not modify the source conditions.
        for simulation_index, boundaries in enumerate(deepcopy(list(simulations))):
            for condition in boundaries.conditions:
                if type(condition) is PeriodicCondition:
                    count = len(condition.coordinates)
                    left = slice(periodic_offset, periodic_offset + count)
                    right = slice(left.stop, left.stop + count)
                    periodic_offset = right.stop
                    periodic_points.extend((condition.coordinates, condition.paired_coordinates))
                    batch.periodic_conditions.append((simulation_index, left, right, condition))
                    continue
                if type(condition) not in (ValueCondition, FunctionCondition):
                    batch.separate_conditions.append((simulation_index, condition))
                    continue

                boundary = condition.boundary
                key = (simulation_index, boundary)
                if key not in seen:
                    seen[key] = condition.coordinates
                    points.setdefault(boundary, []).append(condition.coordinates)
                    if key not in rows:
                        start = offsets.get(boundary, 0)
                        rows[key] = slice(start, start + len(condition.coordinates))
                        offsets[boundary] = rows[key].stop
                elif not torch.equal(condition.coordinates, seen[key]):
                    raise ValueError(f"Frame {frame_index}, simulation {simulation_index}: "
                                     "conditions on the same boundary must use identical points")

                batch.conditions.setdefault(boundary, []).append((simulation_index, rows[key], condition))

        batch.coordinates = {boundary: torch.cat(points[boundary])
                             for boundary in Boundary if boundary in points}
        if periodic_points:
            batch.periodic_coordinates = torch.cat(periodic_points)
        batches.append(batch)
    return batches


def _boundary_layout(simulations, fields, axes, frame_index):
    """Validate coordinates and describe the structure that must stay fixed."""
    layout = []
    for simulation_index, boundaries in enumerate(simulations):
        location = f"Frame {frame_index}, simulation {simulation_index}"
        if not boundaries.conditions or (boundaries.fields, boundaries.axes) != (fields, axes):
            raise ValueError(f"{location}: expected nonempty conditions with matching fields and axes")

        conditions = []
        for index, condition in enumerate(boundaries.conditions):
            context = f"{location}, condition {index}"
            if (condition.fields, condition.axes) != (fields, axes):
                raise ValueError(f"{context}: condition fields and axes must match")
            coordinates = [condition.coordinates]
            if isinstance(condition, PeriodicCondition):
                coordinates.append(condition.paired_coordinates)

            for points in coordinates:
                if points.ndim != 2 or points.shape[1] != len(axes) or len(points) == 0:
                    raise ValueError(f"{context}: boundary coordinates must be nonempty and match the axes")
                if points.device.type != "cpu":
                    raise ValueError(f"{context}: prepare boundaries before transferring them to GPU")

            if coordinates[0].shape != coordinates[-1].shape:
                raise ValueError(f"{context}: periodic coordinates must have matching shapes; "
                                 "point count must stay fixed across frames")

            conditions.append((type(condition), condition.boundary, tuple(p.shape for p in coordinates)))
        layout.append(conditions)
    return layout
