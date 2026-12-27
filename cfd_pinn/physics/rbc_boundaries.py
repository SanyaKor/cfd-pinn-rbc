"""Explicit RBC conditions, separate from loading data and sampling points."""
from cfd_pinn.physics.boundary_conditions import (
    Boundary, BoundaryConditions, ValueCondition, PeriodicCondition,
)
from cfd_pinn.checkpoint import LEGACY_FIELDS, LEGACY_INPUTS


def create_boundaries(points, *, axes=LEGACY_INPUTS[:3], fields=LEGACY_FIELDS):

    boundaries = BoundaryConditions(fields=fields, axes=axes)
    for side, buoyancy in ((Boundary.BOTTOM, 1.0), (Boundary.TOP, 0.0)):
        for field, value in (("ux", 0.0), ("uy", 0.0), ("b", buoyancy)):
            boundaries.add(ValueCondition, boundary=side, coordinates=points[side], field=field, value=value)

    boundaries.add(
        PeriodicCondition,
        boundary=Boundary.LEFT,
        coordinates=points[Boundary.LEFT],
        paired_boundary=Boundary.RIGHT,
        paired_coordinates=points[Boundary.RIGHT],
        periodic_fields=fields,
        derivative_orders=((), ("x",)),
    )
    return boundaries
