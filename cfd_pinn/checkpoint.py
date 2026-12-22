from pathlib import Path

import torch

# Checkpoints published before column names were stored use this layout.
LEGACY_INPUTS = ("x", "y", "t", "Pr", "Ra")
LEGACY_FIELDS = ("ux", "uy", "p", "b")


def load_checkpoint(checkpoint_path, *, simulations, snapshot_indices):
    """Load a compatible checkpoint, or return None for a fresh run."""
    if checkpoint_path is None:
        return None
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = saved["model_config"]
    if (tuple(model.get("input_names", LEGACY_INPUTS)) != simulations[0].input_names
            or tuple(model.get("field_names", LEGACY_FIELDS)) != simulations[0].field_names):
        raise ValueError("Checkpoint uses a different input or field order")
    if saved["training_cases"] != [sim.parameters for sim in simulations]:
        raise ValueError("Checkpoint uses different training cases")
    if saved.get("snapshot_indices") != snapshot_indices:
        raise ValueError("Checkpoint uses different snapshots")
    return saved


def restore_training(saved, network, optimizer, config):
    """Restore weights and reuse optimizer history when the optimizer and active loss weights match."""
    if saved is None:
        return 0
    if saved['model_config'].get('activation', 'tanh') != network.activation:
        raise ValueError('Checkpoint activation differs from configured activation')
    network.load_state_dict(saved['model'])

    training = saved.get('training_config', {})
    same_optimizer = training.get('optimizer', 'Adam').lower() == config.OPTIMIZER.lower()
    same_loss = all(
        training.get(name.lower()) == getattr(config, name)
        for name in ('CONTINUITY_WEIGHT', 'MOMENTUM_WEIGHT', 'TEMPERATURE_WEIGHT')
    )
    same_loss &= training.get("boundary_weight", 0.) == config.BOUNDARY_WEIGHT
    # Older checkpoints may contain data weights that are no longer used.
    same_loss &= all(w == 1. for w in (saved.get('data_loss') or {}).get('weights', []))
    if same_optimizer and same_loss:
        optimizer.load_state_dict(saved['optimizer'])
        if isinstance(optimizer, torch.optim.Adam):
            for group in optimizer.param_groups:
                group['lr'] = config.LEARNING_RATE
    else:
        print('Optimizer or loss weights changed; fresh optimizer state')
    return saved.get('total_epochs', saved['epochs'])


def save_checkpoint(checkpoint_path, *, network, optimizer, normalizer,
                    history, simulations, config, completed_epochs):
    """Save training state and metadata, replacing the destination after writing."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")

    torch.save(
        {
            "model": network.state_dict(),
            "optimizer": optimizer.state_dict(),
            "normalizer": normalizer.parameters,
            "history": history,
            "model_config": {
                "n_input": len(network.input_names),
                "n_output": len(network.field_names),
                "input_names": network.input_names,
                "field_names": network.field_names,
                "n_hidden": config.N_HIDDEN,
                "n_hidden_layers": config.N_HIDDEN_LAYERS,
                "activation": network.activation,
                "sine_first_layer_scale": network.sine_first_layer_scale,
            },
            "training_config": {
                "optimizer": type(optimizer).__name__,
                "derivatives": "manual",
                "seed": getattr(config, "SEED", None),
                "resume_from": str(config.RESUME_CHECKPOINT) if config.RESUME_CHECKPOINT else None,
                "temperature_weight": config.TEMPERATURE_WEIGHT,
                "epochs": config.EPOCHS,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "simulations_per_batch": config.SIMULATIONS_PER_BATCH,
                "continuity_weight": config.CONTINUITY_WEIGHT,
                "momentum_weight": config.MOMENTUM_WEIGHT,
                "boundary_weight": config.BOUNDARY_WEIGHT,
            },
            "training_cases": [sim.parameters for sim in simulations],
            "snapshot_indices": config.SNAPSHOT_INDICES,
            "epochs": completed_epochs,
            "simulation_parameters": {
                sim.id: sim.parameters
                for sim in simulations
            },
        },
        temporary_path
    )
    temporary_path.replace(checkpoint_path)

    print(f"Saved checkpoint: {checkpoint_path}")
