from pathlib import Path

import h5py
import numpy as np
import torch

from cfd_pinn.data.simulations import Simulation
from cfd_pinn.physics.boundary_conditions import Boundary
from cfd_pinn.physics.rbc_boundaries import create_boundaries


def _wall_points(x, y, time, axes):
    x, y = np.broadcast_arrays(x, y)
    columns = {"x": x, "y": y, "t": np.full(x.size, time)}
    return torch.tensor(np.column_stack([columns[name] for name in axes]), dtype=torch.get_default_dtype())



def load_rbc_simulations(data_root: Path, snapshot_indices: list[int] | None = None) -> list[Simulation]:
    """Read one trajectory per file. Dictionary order defines the tensor columns."""
    data_root = Path(data_root)
    paths = [data_root] if data_root.is_file() else sorted(data_root.glob("*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No RBC files found: {data_root}")

    simulations = []
    for path in paths:

        coords, fields, boundaries = [], [], []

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

            for i in indices:
                coordinates = {"x": x.ravel(), "y": y.ravel(), "t": np.full(x.size, times[i])}
                velocity = f["t1_fields/velocity"][0, i]
                values = {
                    "ux": velocity[..., 0].ravel(),
                    "uy": velocity[..., 1].ravel(),
                    "p": f["t0_fields/pressure"][0, i].ravel(),
                    "b": f["t0_fields/buoyancy"][0, i].ravel(),
                }
                coords.append(np.column_stack(tuple(coordinates.values())))
                fields.append(np.column_stack(tuple(values.values())))

                # The physical walls are at y=0 and y=1, outside the collocation nodes.
                axes = tuple(coordinates)
                points = {
                    Boundary.BOTTOM: _wall_points(grid_x, 0., times[i], axes),
                    Boundary.TOP: _wall_points(grid_x, 1., times[i], axes),
                    Boundary.LEFT: _wall_points(0., grid_y, times[i], axes),
                    Boundary.RIGHT: _wall_points(4., grid_y, times[i], axes),
                }

                boundaries.append(create_boundaries(points, axes=axes, fields=tuple(values)))

        simulations.append(Simulation(
            axes=axes,
            field_names=tuple(values),
            parameters=parameters,
            coords=coords,
            fields=fields,
            boundaries=boundaries,
        ))
    return simulations
