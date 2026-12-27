"""Explicit RBC conditions, separate from loading data and sampling points."""
from cfd_pinn.physics.boundary_conditions import (
    Boundary, BoundaryConditions, ValueCondition, PeriodicCondition,
)
from cfd_pinn.checkpoint import LEGACY_FIELDS, LEGACY_INPUTS


def create_boundaries(points, *, axes=LEGACY_INPUTS[:3], fields=LEGACY_FIELDS):

    boundaries = BoundaryConditions(fields=fields, axes=axes)
    boundaries.add_many([
        (
            ValueCondition,
            dict(
                boundary=Boundary.BOTTOM,
                coordinates=points[Boundary.BOTTOM],
                field="ux", value=0.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.BOTTOM,
                coordinates=points[Boundary.BOTTOM],
                field="uy", value=0.0)
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.BOTTOM,
                coordinates=points[Boundary.BOTTOM],
                field="b",
                value=1.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.TOP,
                coordinates=points[Boundary.TOP],
                field="ux",
                value=0.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.TOP,
                coordinates=points[Boundary.TOP],
                field="uy",
                value=0.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.TOP,
                coordinates=points[Boundary.TOP],
                field="b",
                value=0.0
            )
        ),
        (
            PeriodicCondition,
            dict(
                boundary=Boundary.LEFT,
                coordinates=points[Boundary.LEFT],
                paired_boundary=Boundary.RIGHT,
                paired_coordinates=points[Boundary.RIGHT],
                periodic_fields=fields,
                derivative_orders=((), ("x",))
            )
        )
    ])
    return boundaries
