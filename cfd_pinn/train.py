from collections.abc import Sequence
from time import perf_counter

import torch

from cfd_pinn.physics.boundary_conditions import compute_batched_boundary_loss
from cfd_pinn.physics.physics_system import PhysicsSystem
from cfd_pinn.pinn import PINN
from cfd_pinn.data.batches import SimulationBatch

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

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
    completed_epochs=0,
):
    """Train prepared batches with equal simulation and frame weights.

    The optimizer selects Adam-style steps or L-BFGS with repeated closure calls.
    An epoch is one optimizer.step(); L-BFGS may run several internal iterations.
    Batches must be fixed, on the model device, and process rows independently.
    Adam metrics describe weights before the step; L-BFGS metrics describe accepted
    weights after the step (one extra forward evaluation, without weight backward).
    """

    if not batches:
        raise ValueError("At least one batch is required")

    if boundary_weight and any(not batch.boundaries for batch in batches):
        raise ValueError("Boundary loss requires boundary conditions for each batch")

    simulation_ids = [sim_id for batch in batches for sim_id in batch.simulation_ids]

    n_simulations = len(simulation_ids)

    if len(set(simulation_ids)) != n_simulations:
        raise ValueError("Simulation IDs must be unique; give repeated copies distinct IDs")

    loss_names = ("data", "physics", "continuity", "momentum", "temperature", "boundary", "total")
    history = {
        "total": [],
        "closure_evaluations": 0,
        "samples": {
            sim_id: {name: [] for name in loss_names}
            for sim_id in simulation_ids
        }
    }

    physics_weights = dict(continuity=continuity_weight,
                           momentum=momentum_weight,
                           temperature=temperature_weight)

    use_physics = any(physics_weights.values())

    network.train()
    parameters = tuple(p for p in network.parameters() if p.requires_grad)

    batch_layout = []
    for batch in batches:
        batch_size = len(batch.simulation_ids)
        n_frames = len(batch.coords)
        weight = batch_size / (n_simulations * n_frames)
        batch_layout.append((batch, batch_size, n_frames, weight))

    def evaluate(backward):
        batch_metrics = []

        for batch, batch_size, n_frames, weight in batch_layout:

            n_points = batch.points_per_frame
            metric_sums = batch.targets[0].new_zeros((batch_size, len(loss_names)))

            for frame_index in range(n_frames):

                coords = batch.coords[frame_index].detach()
                targets = batch.targets[frame_index]

                if use_physics:
                    prediction, derivatives = network.forward_with_derivatives(coords)

                    residuals = physics.residuals(derivatives, coefficients=batch.coefficients)
                    physics_losses: dict[str, torch.Tensor] = {}

                    for name, components in residuals.items():
                        component_losses = [r.square().reshape(batch_size, n_points).mean(dim=1)
                                            for r in components]
                        physics_losses[name] = (component_losses[0] if len(component_losses) == 1
                                                else torch.stack(component_losses).mean(dim=0))
                    del derivatives, residuals, components, component_losses
                else:
                    prediction = network(coords)
                    physics_losses = {name: targets.new_zeros(batch_size) for name in physics_weights}

                data_loss: torch.Tensor = (prediction - targets).square().reshape(batch_size, -1).mean(dim=1)
                physics_loss = (
                    continuity_weight * physics_losses["continuity"]
                    + momentum_weight * physics_losses["momentum"]
                    + temperature_weight * physics_losses["temperature"]
                )

                data_physics_loss = data_loss + physics_loss
                if backward:
                    (data_physics_loss.mean() * weight).backward(inputs=parameters)

                boundary_loss = torch.zeros_like(data_loss)
                if boundary_weight != 0:
                    boundary_loss = compute_batched_boundary_loss(
                        network,
                        batch.boundaries[frame_index]
                    )

                    if backward:
                        (boundary_weight * boundary_loss.mean() * weight).backward(inputs=parameters)

                # Accumulate all simulations and metrics together, without
                # creating autograd graphs or launching per-scalar operations.
                with torch.no_grad():
                    total_loss = data_physics_loss + boundary_loss * boundary_weight

                    frame_metrics = torch.stack((
                        data_loss, physics_loss,
                        physics_losses["continuity"], physics_losses["momentum"],
                        physics_losses["temperature"], boundary_loss, total_loss,
                    ), dim=1)

                    metric_sums.add_(frame_metrics)

                # Also release graphs during the post-step metrics evaluation.
                del prediction, data_loss, physics_losses
                del physics_loss, data_physics_loss, boundary_loss

            batch_metrics.append(metric_sums.div_(n_frames))

        return torch.cat(batch_metrics)


    is_lbfgs = isinstance(optimizer, torch.optim.LBFGS)
    device = next(network.parameters()).device
    synchronize(device)
    training_started = perf_counter()

    for epoch in range(1, epochs + 1):
        closure_calls = 0
        batch_metrics = None

        def closure():
            nonlocal batch_metrics, closure_calls
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)
            batch_metrics = evaluate(backward=True)
            return batch_metrics[:, -1].mean()

        if is_lbfgs:
            optimizer.step(closure)
            # The last line-search trial is not necessarily the accepted point.
            batch_metrics = evaluate(backward=False)
        else:
            closure()
            optimizer.step()

        epoch_metrics = batch_metrics.cpu().tolist()
        history["closure_evaluations"] += closure_calls

        for sim_id, metrics in zip(simulation_ids, epoch_metrics):
            for name, value in zip(loss_names, metrics):
                history["samples"][sim_id][name].append(value)

        epoch_total = sum(row[-1] for row in epoch_metrics) / n_simulations
        history["total"].append(epoch_total)
        epoch_physics = sum(row[1] for row in epoch_metrics) / n_simulations
        epoch_bc = sum(row[-2] for row in epoch_metrics) / n_simulations

        details = f"; L-BFGS closure calls={closure_calls}" if is_lbfgs else ""
        print(
            f"[Epoch {completed_epochs + epoch:04d}] Mean total={epoch_total:.3e}; "
            f"Physics loss={epoch_physics:.3e}; BC loss={epoch_bc:.3e}{details}",
            flush=True,
        )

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
