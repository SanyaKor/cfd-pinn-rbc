import torch

import config
from cfd_pinn.checkpoint import (
    checkpoint_schedule,
    load_checkpoint,
    merge_history,
    restore_training,
    save_checkpoint,
)
from cfd_pinn.data.batches import prepare_batches
from cfd_pinn.data.loader import load_rbc_simulations
from cfd_pinn.normalizer import Normalizer
from cfd_pinn.physics.incompressible_les import IncompressibleLESRBC
from cfd_pinn.pinn import PINN
from cfd_pinn.train import train
from cfd_pinn.utils import setup_precision


def _select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _prepare_data(simulations, saved, batch_size, device, *, include_bc=True):

    normalizer = Normalizer()

    if saved is None:
        normalizer.fit_simulations(simulations)
    else:
        normalizer.parameters = saved["normalizer"]
        normalizer.to(dtype=torch.get_default_dtype())

        # Simulation IDs are allocated per process. Keep the keys used by saved metrics.
        for sim, saved_id in zip(simulations, saved["history"]["samples"], strict=True):
            sim.id = saved_id

    batches = prepare_batches(simulations, batch_size, include_bc=include_bc, normalizer=normalizer)
    normalizer.to(device)

    for batch in batches:
        batch.to(device)

    return normalizer, batches


def _create_optimizer(network, config, name=None):

    name = (name or config.OPTIMIZER).lower()
    if name == "adam":
        return torch.optim.Adam(network.parameters(), lr=config.LEARNING_RATE)
    if name == "lbfgs":
        return torch.optim.LBFGS(
            network.parameters(), line_search_fn="strong_wolfe",
            max_iter=config.LBFGS_MAX_ITER, tolerance_change=config.LBFGS_TOLERANCE_CHANGE,
        )
    raise ValueError(f"Unknown optimizer: {name}")


def _print_training_summary(config, device, optimizer, completed, interval, count):
    options = optimizer.param_groups[0]
    details = f"lr={options['lr']:g}"
    if isinstance(optimizer, torch.optim.LBFGS):
        details += (f", max_iter={options['max_iter']}, tolerance_change={options['tolerance_change']:g}"
                    f", tolerance_grad={options['tolerance_grad']:g}, search={options['line_search_fn']}")
    schedule = "final only"
    if interval:
        schedule = "every epoch" if interval == 1 else f"every {interval} epochs"
    epochs = f"{config.EPOCHS} ({completed} → {completed + config.EPOCHS})"

    print(
        "\nTraining\n"
        f"  Device       {device} ({config.PRECISION.name})\n"
        f"  Network      {config.N_HIDDEN_LAYERS} × {config.N_HIDDEN}, {config.ACTIVATION}\n"
        f"  Optimizer    {type(optimizer).__name__} ({details})\n"
        f"  Simulations  {count} (batch={config.SIMULATIONS_PER_BATCH}, seed={config.SEED})\n"
        f"  Input        {config.RBC_FILE}\n"
        f"  Resume       {config.RESUME_CHECKPOINT or 'fresh run'}\n"
        f"  PDE weights  continuity={config.CONTINUITY_WEIGHT:g}, momentum={config.MOMENTUM_WEIGHT:g}, "
        f"temperature={config.TEMPERATURE_WEIGHT:g}\n"
        f"  Frames       {len(config.SNAPSHOT_INDICES)}\n"
        f"  Epochs       {epochs}\n"
        f"  BC weight    {config.BOUNDARY_WEIGHT:g}\n"
        f"  Checkpoints  {schedule}\n"
        f"  Output       {config.CHECKPOINT_PATH}\n"
    )


def run(config=config, *, on_checkpoint=None):

    interval = getattr(config, "CHECKPOINT_INTERVAL", None)
    if interval is not None and (isinstance(interval, bool) or not isinstance(interval, int) or interval < 1):
        raise ValueError("CHECKPOINT_INTERVAL must be a positive integer or None")
    if config.EPOCHS < 0:
        raise ValueError("EPOCHS must be nonnegative")

    setup_precision(config.PRECISION)
    torch.manual_seed(config.SEED)
    device = _select_device()

    simulations = load_rbc_simulations(config.RBC_FILE, snapshot_indices=config.SNAPSHOT_INDICES)

    saved = load_checkpoint(
        config.RESUME_CHECKPOINT,
        simulations=simulations,
        snapshot_indices=config.SNAPSHOT_INDICES,
    )

    normalizer, batches = _prepare_data(
        simulations, saved, config.SIMULATIONS_PER_BATCH, device,
        include_bc=bool(config.BOUNDARY_WEIGHT or on_checkpoint),
    )

    physics = IncompressibleLESRBC()
    network = PINN.from_simulation(
        simulations[0],
        n_hidden=config.N_HIDDEN,
        n_hidden_layers=config.N_HIDDEN_LAYERS,
        normalizer=normalizer,
        activation=config.ACTIVATION,
        sine_first_layer_scale=config.SINE_FIRST_LAYER_SCALE,
    ).to(device)

    optimizer = _create_optimizer(network, config)
    completed = restore_training(saved, network, optimizer, config)
    history = saved["history"] if saved is not None else None
    target = completed + config.EPOCHS

    if any((config.CONTINUITY_WEIGHT, config.MOMENTUM_WEIGHT, config.TEMPERATURE_WEIGHT)):
        network.forward_with_derivatives = torch.compile(network.forward_with_derivatives)

    _print_training_summary(config, device, optimizer, completed, interval, len(simulations))

    if on_checkpoint is not None:
        on_checkpoint(network, batches, completed)

    for next_epoch, paths in checkpoint_schedule(completed, target, interval, config.CHECKPOINT_PATH):
        segment = train(
            network=network,
            optimizer=optimizer,
            physics=physics,
            batches=batches,
            epochs=next_epoch - completed,
            continuity_weight=config.CONTINUITY_WEIGHT,
            momentum_weight=config.MOMENTUM_WEIGHT,
            temperature_weight=config.TEMPERATURE_WEIGHT,
            boundary_weight=config.BOUNDARY_WEIGHT,
            completed_epochs=completed,
        )

        history = merge_history(history, segment, completed)
        completed = next_epoch
        save_checkpoint(
            paths[0], copies=paths[1:],
            network=network,
            optimizer=optimizer,
            normalizer=normalizer,
            history=history,
            simulations=simulations,
            config=config,
            completed_epochs=completed,
        )

        if on_checkpoint is not None:
            on_checkpoint(network, batches, completed)

    return network, simulations, history


if __name__ == "__main__":
    run()
