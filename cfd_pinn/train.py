from collections.abc import Sequence
from time import perf_counter

import torch

from cfd_pinn.data.batches import SimulationBatch
from cfd_pinn.physics.boundary_conditions import compute_batched_boundary_loss
from cfd_pinn.physics.incompressible_les import IncompressibleLESRBC
from cfd_pinn.physics.physics_system import PhysicsSystem
from cfd_pinn.pinn import PINN


LOSS_NAMES = ("data", "physics", "continuity", "momentum", "temperature", "boundary", "total")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

@torch.compile
def frame_mse(network, coordinates, targets, simulations):

    error = network(coordinates) - targets

    return error.square().reshape(
        simulations, -1, targets.shape[-1]
    ).mean(dim=1)


@torch.no_grad()
def relative_l2(network, batch):

    simulations = len(batch.simulation_ids)
    error = torch.zeros_like(batch.energy)

    for x, y in zip(batch.inputs, batch.targets):
        error.add_(frame_mse(network, x, y, simulations))

    relative = (error / len(batch.inputs) / batch.energy).sqrt()
    weights = 0.5 / (batch.energy * relative.clamp_min(1e-12))

    return relative.mean(dim=1), weights

def _frame_metrics(
    network, physics,
    batch: SimulationBatch,
    index: int,
    weights: dict[str, float],
    frame_weight: float, parameters,
    relative: torch.Tensor,
    relative_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute per-simulation losses and optionally accumulate this frame's gradients."""
    coords = batch.inputs[index].detach()
    targets = batch.targets[index]
    batch_size = len(batch.simulation_ids)

    with torch.set_grad_enabled(parameters is not None):
        active = tuple(name for name in ("continuity", "momentum", "temperature") if weights[name])
        zero = targets.new_zeros(batch_size)
        if active:
            if isinstance(physics, IncompressibleLESRBC) and len(active) < 3:
                prediction, derivatives = network.forward_with_derivatives(
                    coords, spatial_first_only=active == ("continuity",),
                )
                residuals = physics.residuals(derivatives, coefficients=batch.coefficients, active=active)
            else:
                prediction, derivatives = network.forward_with_derivatives(coords)
                residuals = physics.residuals(derivatives, coefficients=batch.coefficients)
            shape = (batch_size, -1)

            losses: dict[str, torch.Tensor] = {}
            for name, components in residuals.items():
                terms = [component.square().reshape(shape).mean(dim=1) for component in components]
                losses[name] = terms[0] if len(terms) == 1 else torch.stack(terms).mean(dim=0)

            continuity = losses.get("continuity", zero)
            momentum = losses.get("momentum", zero)
            temperature = losses.get("temperature", zero)

            physics_loss = (
                continuity * weights["continuity"]
                + momentum * weights["momentum"]
                + temperature * weights["temperature"]
            )

        else:
            prediction = network(coords)
            continuity = momentum = temperature = physics_loss = zero

        mse = (prediction - targets).square().reshape(
            batch_size, -1, targets.shape[-1]
        ).mean(dim=1)

        data_loss = relative
        interior_loss = (mse * relative_weights).mean(dim=1) + physics_loss

    # Release the interior graph before building the boundary graph.
    if parameters is not None:
        (interior_loss.mean() * frame_weight).backward(inputs=parameters)

    boundary_weight = weights["boundary"]
    if boundary_weight:
        with torch.set_grad_enabled(parameters is not None):
            boundary_loss = compute_batched_boundary_loss(network, batch.boundaries[index])
        if parameters is not None:
            (boundary_weight * boundary_loss.mean() * frame_weight).backward(inputs=parameters)
    else:
        boundary_loss = torch.zeros_like(data_loss)

    with torch.no_grad():
        total = data_loss + physics_loss + boundary_loss * boundary_weight

        metrics = (
            data_loss,
            physics_loss,
            continuity,
            momentum,
            temperature,
            boundary_loss,
            total,
        )

        return torch.stack(metrics, dim=1)


def _record_epoch(history, metrics, epoch, closure_calls, is_lbfgs):
    rows = metrics.cpu().tolist()
    samples = history["samples"]
    for sample, row in zip(samples.values(), rows, strict=True):
        for name, value in zip(LOSS_NAMES, row, strict=True):
            sample[name].append(value)

    means = {
        name: sum(sample[name][-1] for sample in samples.values()) / len(samples)
        for name in ("total", "data", "physics", "boundary")
    }
    total = means["total"]
    history["total"].append(total)
    history["closure_evaluations"] += closure_calls

    details = f"; L-BFGS closure calls={closure_calls}" if is_lbfgs else ""
    print(
        f"[Epoch {epoch:04d}] Mean total={total:.3e}; Data loss={means['data']:.3e}; "
        f"Physics loss={means['physics']:.3e}; BC loss={means['boundary']:.3e}{details}",
        flush=True,
    )


def train(
    network: PINN,
    optimizer: torch.optim.Optimizer,
    *,
    physics: PhysicsSystem,
    batches: Sequence[SimulationBatch],
    epochs: int,
    continuity_weight: float,
    momentum_weight: float,
    temperature_weight: float,
    boundary_weight: float = 1.0,
    completed_epochs: int = 0,
):
    """Run one optimizer step per epoch, weighting simulations and frames equally.

    Adam reports metrics before the step. L-BFGS reports them at the accepted weights.
    """
    if not batches:
        raise ValueError("At least one batch is required")
    if boundary_weight and any(not batch.boundaries for batch in batches):
        raise ValueError("Boundary loss requires boundary conditions for each batch")

    simulation_ids = [sim_id for batch in batches for sim_id in batch.simulation_ids]
    n_simulations = len(simulation_ids)
    if len(set(simulation_ids)) != n_simulations:
        raise ValueError("Simulation IDs must be unique; give repeated copies distinct IDs")

    history = {
        "total": [],
        "closure_evaluations": 0,
        "samples": {sim_id: {name: [] for name in LOSS_NAMES} for sim_id in simulation_ids},
    }

    weights = {
        "continuity": continuity_weight,
        "momentum": momentum_weight,
        "temperature": temperature_weight,
        "boundary": boundary_weight,
    }

    network.train()
    parameters = tuple(p for p in network.parameters() if p.requires_grad)
    is_lbfgs = isinstance(optimizer, torch.optim.LBFGS)

    def evaluate(*, backward):
        nonlocal closure_calls
        if backward:
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)

        metrics = []
        for batch in batches:
            batch_size = len(batch.simulation_ids)
            n_frames = len(batch.inputs)
            frame_weight = batch_size / (n_simulations * n_frames)
            sums = batch.targets[0].new_zeros((batch_size, len(LOSS_NAMES)))

            relative, relative_weights = relative_l2(network, batch)

            for index in range(n_frames):
                frame = _frame_metrics(
                    network, physics, batch, index, weights, frame_weight,
                    parameters if backward else None,
                    relative, relative_weights,
                )
                sums.add_(frame)

            metrics.append(sums.div_(n_frames))

        return torch.cat(metrics)

    device = next(network.parameters()).device
    synchronize(device)
    training_started = perf_counter()

    for epoch in range(1, epochs + 1):
        closure_calls = 0
        if is_lbfgs:
            optimizer.step(lambda: evaluate(backward=True)[:, -1].mean())
            # The last line-search trial may differ from the accepted point.
            metrics = evaluate(backward=False)
        else:
            metrics = evaluate(backward=True)
            optimizer.step()

        _record_epoch(history, metrics, completed_epochs + epoch, closure_calls, is_lbfgs)

    # Include completion of the final optimizer step on the accelerator.
    synchronize(device)

    elapsed = perf_counter() - training_started
    history["training_seconds"] = elapsed
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)

    print(
        f"Training time: {hours:02d}:{minutes:02d}:{seconds:02d} ({elapsed:.2f} s)",
        flush=True,
    )

    return history
