"""RBC equations evaluated from precomputed physical derivatives."""

import torch

from cfd_pinn.checkpoint import LEGACY_INPUTS


def transport_coefficients(pr, ra):
    return torch.sqrt(pr / ra), torch.rsqrt(ra * pr)


@torch.no_grad()
def compute_coefficients(coordinates, input_names=LEGACY_INPUTS):
    """Support standalone evaluations without a prepared batch."""
    pr = coordinates[:, input_names.index("Pr")]
    ra = coordinates[:, input_names.index("Ra")]
    return transport_coefficients(pr, ra)


def continuity_residual(derivatives):

    # Equation 1: incompressibility (u = ux, v = uy).
    # du/dx + dv/dy = 0.

    dudx = derivatives.get("ux", ["x"])
    dvdy = derivatives.get("uy", ["y"])

    return dudx + dvdy


def momentum_residuals(derivatives, nu=None):

    if nu is None:
        nu, _ = compute_coefficients(derivatives.coords, derivatives.input_names)

    u, v = derivatives.get("ux"), derivatives.get("uy")

    # Equation 2a: horizontal momentum.
    # du/dt + u*du/dx + v*du/dy = -dp/dx + nu*laplacian(u).

    dudt = derivatives.get("ux", ["t"])
    dudx = derivatives.get("ux", ["x"])
    dudy = derivatives.get("ux", ["y"])

    dpdx = derivatives.get("p", ["x"])
    dudxx = derivatives.get("ux", ["x", "x"])
    dudyy = derivatives.get("ux", ["y", "y"])

    momentum_x = dudt + u * dudx + v * dudy + dpdx - nu * (dudxx + dudyy)

    # Equation 2b: vertical momentum, including buoyancy b.
    # dv/dt + u*dv/dx + v*dv/dy = -dp/dy + nu*laplacian(v) + b.

    dvdt = derivatives.get("uy", ["t"])
    dvdx = derivatives.get("uy", ["x"])
    dvdy = derivatives.get("uy", ["y"])

    dpdy = derivatives.get("p", ["y"])
    dvdxx = derivatives.get("uy", ["x", "x"])
    dvdyy = derivatives.get("uy", ["y", "y"])

    b = derivatives.get("b")

    momentum_y = dvdt + u * dvdx + v * dvdy + dpdy - nu * (dvdxx + dvdyy) - b
    return momentum_x, momentum_y


def temperature_residual(derivatives, kappa=None):

    # Equation 3: temperature / buoyancy transport.
    # db/dt + u*db/dx + v*db/dy = kappa*laplacian(b)

    if kappa is None:
        _, kappa = compute_coefficients(derivatives.coords, derivatives.input_names)

    dbdt = derivatives.get("b", ["t"])
    dbdx = derivatives.get("b", ["x"])
    dbdy = derivatives.get("b", ["y"])

    ux = derivatives.get("ux")
    uy = derivatives.get("uy")

    dbdxx = derivatives.get("b", ["x", "x"])
    dbdyy = derivatives.get("b", ["y", "y"])

    return dbdt + ux * dbdx + uy * dbdy - kappa * (dbdxx + dbdyy)


def residuals(derivatives, coefficients=None, *, active=None):
    if coefficients is None and (active is None or "momentum" in active or "temperature" in active):
        coefficients = compute_coefficients(derivatives.coords, derivatives.input_names)
    nu, kappa = coefficients if coefficients is not None else (None, None)
    result = {}
    if active is None or "continuity" in active:
        result["continuity"] = (continuity_residual(derivatives),)
    if active is None or "momentum" in active:
        result["momentum"] = momentum_residuals(derivatives, nu)
    if active is None or "temperature" in active:
        result["temperature"] = (temperature_residual(derivatives, kappa),)
    return result
