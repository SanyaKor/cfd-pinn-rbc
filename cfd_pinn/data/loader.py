from pathlib import Path

import h5py
import numpy as np
import torch

from cfd_pinn.data.simulations import Simulation
from cfd_pinn.physics.boundary_conditions import Boundary
from cfd_pinn.physics.rbc_boundaries import create_boundaries


def _wall_points(x, y, time, parameters):
    columns = np.broadcast_arrays(x, y, time, *parameters.values())
    return torch.as_tensor(np.column_stack(columns), dtype=torch.get_default_dtype())


def load_rbc_simulations(data_root: Path, snapshot_indices: list[int] | None = None) -> list[Simulation]:
    """Read one trajectory per file. Dictionary order defines the tensor columns."""
    data_root = Path(data_root)
    paths = [data_root] if data_root.is_file() else sorted(data_root.glob("*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No RBC files found: {data_root}")

    simulations = []
    for path in paths:

        boundaries = []

        with h5py.File(path, "r") as f:
            if f["t0_fields/buoyancy"].shape[0] != 1:
                raise ValueError(f"Expected one prepared trajectory: {path}")
            parameters = {
                "Pr": float(f["scalars/Prandtl"][()]),
                "Ra": float(f["scalars/Rayleigh"][()]),
            }

            grid_x, grid_y = f["dimensions/x"][:], f["dimensions/y"][:]
            x, y = np.meshgrid(grid_x, grid_y, indexing="ij")
            times = f["dimensions/time"][:]
            indices = list(range(len(times))) if snapshot_indices is None else list(snapshot_indices)

            if not indices or len(set(indices)) != len(indices):
                raise ValueError("Snapshot indices must be nonempty and unique")
            if any(not isinstance(i, int) or not 0 <= i < len(times) for i in indices):
                raise ValueError(f"Invalid snapshot indices: {indices}")

            grid = torch.as_tensor(np.column_stack((x.ravel(), y.ravel())), dtype=torch.get_default_dtype())
            fields = grid.new_empty(len(indices), len(grid), 4)
            input_names = ("x", "y", "t", *parameters)
            field_names = ("ux", "uy", "p", "b")
            time_bounds = None
            if len(indices) == 1:
                i = indices[0]
                time_bounds = (float(times[max(i - 1, 0)]), float(times[min(i + 1, len(times) - 1)]))

            for frame, i in enumerate(indices):
                velocity = f["t1_fields/velocity"][0, i]
                fields[frame, :, :2] = torch.from_numpy(velocity.reshape(-1, 2))
                fields[frame, :, 2] = torch.from_numpy(f["t0_fields/pressure"][0, i].ravel())
                fields[frame, :, 3] = torch.from_numpy(f["t0_fields/buoyancy"][0, i].ravel())

                # The physical walls are at y=0 and y=1, outside the collocation nodes.
                points = {
                    Boundary.BOTTOM: _wall_points(grid_x, 0., times[i], parameters),
                    Boundary.TOP: _wall_points(grid_x, 1., times[i], parameters),
                    Boundary.LEFT: _wall_points(0., grid_y, times[i], parameters),
                    Boundary.RIGHT: _wall_points(4., grid_y, times[i], parameters),
                }

                boundaries.append(create_boundaries(points, axes=input_names, fields=field_names))

        simulations.append(Simulation(
            field_names=field_names,
            parameters=parameters,
            grid=grid,
            time=grid.new_tensor(times[indices]),
            time_bounds=time_bounds,
            fields=fields,
            boundaries=boundaries,
        ))
    return simulations
