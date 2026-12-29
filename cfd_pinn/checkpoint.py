from hashlib import sha256
from itertools import chain
from pathlib import Path
from shutil import copyfile

import torch

# Checkpoints published before column names were stored use this layout.
LEGACY_INPUTS = ("x", "y", "t", "Pr", "Ra")
LEGACY_FIELDS = ("ux", "uy", "p", "b")


def _geometry(sim):
    digest = sha256()
    for tensor in (sim.grid, sim.time):
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().double().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_checkpoint(checkpoint_path, *, simulations, snapshot_indices):
    """Load a compatible checkpoint, or return None for a fresh run."""
    if checkpoint_path is None:
        return None

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = saved["model_config"]
    inputs = tuple(model.get("input_names", LEGACY_INPUTS))
    fields = tuple(model.get("field_names", LEGACY_FIELDS))

    if inputs != simulations[0].input_names or fields != simulations[0].field_names:
        raise ValueError("Checkpoint uses a different input or field order")
    if saved["training_cases"] != [sim.parameters for sim in simulations]:
        raise ValueError("Checkpoint uses different training cases")
    if saved.get("snapshot_indices") != snapshot_indices:
        raise ValueError("Checkpoint uses different snapshots")
    if len(saved["history"]["samples"]) != len(simulations):
        raise ValueError("Checkpoint history and simulation count differ")
    if "geometry" not in saved:
        print("Legacy checkpoint. Grid and timestamps could not be verified.")
    elif saved["geometry"] != [_geometry(sim) for sim in simulations]:
        raise ValueError("Checkpoint grid or timestamps differ")
    return saved


def restore_training(saved, network, optimizer, config):
    """Restore weights and reuse optimizer history when the optimizer and active loss weights match."""
    if saved is None:
        return 0

    if saved["model_config"].get("activation", "tanh") != network.activation:
        raise ValueError("Checkpoint activation differs from configured activation")
    network.load_state_dict(saved["model"])

    training = saved.get("training_config", {})
    same_optimizer = training.get("optimizer", "Adam").lower() == config.OPTIMIZER.lower()

    # Older checkpoints could weight individual fields. Training now weights them equally.
    data_weights = (saved.get("data_loss") or {}).get("weights", [])

    same_loss = (
        training.get("data_loss", "mse") == "relative_l2"
        and training.get("continuity_weight") == config.CONTINUITY_WEIGHT
        and training.get("momentum_weight") == config.MOMENTUM_WEIGHT
        and training.get("temperature_weight") == config.TEMPERATURE_WEIGHT
        and training.get("boundary_weight", 0.0) == config.BOUNDARY_WEIGHT
        and all(weight == 1.0 for weight in data_weights)
    )

    if same_optimizer and same_loss:
        options = [{k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups]
        optimizer.load_state_dict(saved["optimizer"])
        for group, current in zip(optimizer.param_groups, options, strict=True):
            group.update(current)
    else:
        print("Optimizer or loss weights changed; fresh optimizer state")

    return saved.get("total_epochs", saved["epochs"])


def save_checkpoint(
    checkpoint_path, *, copies=(), network, optimizer, normalizer, history, simulations, config, completed_epochs
):
    """Write the full training state before replacing the destination file."""
    model_config = {
        "n_input": len(network.input_names),
        "n_output": len(network.field_names),
        "input_names": network.input_names,
        "field_names": network.field_names,
        "n_hidden": config.N_HIDDEN,
        "n_hidden_layers": config.N_HIDDEN_LAYERS,
        "activation": network.activation,
        "sine_first_layer_scale": network.sine_first_layer_scale,
    }

    training_config = {
        "optimizer": type(optimizer).__name__,
        "data_loss": "relative_l2",
        "precision": config.PRECISION.name,
        "optimizer_options": {k: v for k, v in optimizer.param_groups[0].items() if k != "params"},
        "learning_rate": optimizer.param_groups[0]["lr"],
        "epochs": config.EPOCHS,
        "seed": getattr(config, "SEED", None),
        "resume_from": str(config.RESUME_CHECKPOINT) if config.RESUME_CHECKPOINT else None,
        "simulations_per_batch": config.SIMULATIONS_PER_BATCH,
        "derivatives": "manual",
        "continuity_weight": config.CONTINUITY_WEIGHT,
        "momentum_weight": config.MOMENTUM_WEIGHT,
        "temperature_weight": config.TEMPERATURE_WEIGHT,
        "boundary_weight": config.BOUNDARY_WEIGHT,
    }

    checkpoint = {
        "model": network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "normalizer": normalizer.parameters,
        "model_config": model_config,
        "training_config": training_config,
        # Keep the same simulation order as the keys of history["samples"].
        "geometry": [_geometry(sim) for sim in simulations],
        "training_cases": [sim.parameters for sim in simulations],
        "snapshot_indices": config.SNAPSHOT_INDICES,
        "history": history,
        "epochs": completed_epochs,
    }

    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
    print(f"Saved checkpoint: {path}")
    for destination in copies:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        copyfile(path, temporary)
        temporary.replace(destination)
        print(f"Saved checkpoint: {destination}")


def merge_history(history, segment, completed):
    """Append a segment to the run's history in place."""
    if history is None:
        return segment

    history["total"].extend(segment["total"])
    for sim_id, metrics in segment["samples"].items():
        previous = history["samples"][sim_id]
        for name, values in metrics.items():
            if name not in previous:
                previous[name] = [0.] * completed
            previous[name].extend(values)

    for name in ("training_seconds", "closure_evaluations"):
        history[name] = history.get(name, 0) + segment[name]
    return history


def checkpoint_schedule(completed, target, interval, final_path):
    """Yield each training segment's final epoch and the files to save there."""
    path = Path(final_path)
    if interval is None or completed == target:
        yield target, (path,)
        return

    # Resume at the next multiple of the interval, even after a partial segment.
    first = (completed // interval + 1) * interval
    for epoch in chain(range(first, target, interval), (target,)):
        numbered = path.with_stem(f"{path.stem}_epoch{epoch}")
        yield epoch, (numbered, path) if epoch == target else (numbered,)
