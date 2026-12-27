# Setup and training


Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.

```bash
uv python install 3.14
uv sync
```

Use a prepared [The Well](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard) HDF5 file with **one trajectory per file**. For a multi-trajectory source, slice each field with `i:i+1` to keep the leading dimension. The [loader](../../cfd_pinn/data/loader.py) reads `dimensions/{x,y,time}`, scalar `scalars/{Prandtl,Rayleigh}`, `t1_fields/velocity` and `t0_fields/{pressure,buoyancy}`.

The default config looks for epoch 43,200 in `outputs/rbc_reweighted/` and then `outputs/`. If neither file exists, training starts from scratch. To select a run explicitly, replace the whole `RESUME_CHECKPOINT` assignment in [config.py](../../config.py).

```python
RBC_FILE = ROOT / "samples" / "rbc" / "train" / "case.hdf5"  # Your prepared file
SNAPSHOT_INDICES = list(range(50, 150))  # Frames 50–149
OPTIMIZER = "adam"
EPOCHS = 1000
RESUME_CHECKPOINT = None
CHECKPOINT_PATH = ROOT / "outputs" / "run_01" / "physics.pt"
```

```bash
uv run python main.py
```

## Configuration

| Setting | Purpose |
|---|---|
| `RBC_FILE`, `SNAPSHOT_INDICES` | Select a file or directory of `.hdf5` files and the frames to load from each. |
| `SIMULATIONS_PER_BATCH` | Simulations processed together. Gradients accumulate across all batches and frames before each update. |
| `N_HIDDEN_LAYERS`, `N_HIDDEN` | Network depth and width. The defaults give 4 hidden layers of 128 neurons each. |
| `ACTIVATION`, `SINE_FIRST_LAYER_SCALE` | Choose `"tanh"` or `"sin"`. The scale multiplies the initial weight range of the first sine layer only. |
| `OPTIMIZER`, `LEARNING_RATE`, `EPOCHS` | Choose `"adam"` or `"lbfgs"`. The learning rate applies to Adam. Epochs count additional optimizer steps. |
| `CONTINUITY_WEIGHT`, `MOMENTUM_WEIGHT`, `TEMPERATURE_WEIGHT` | Scale the three PDE losses. Set all three to zero to skip PDE computation. |
| `BOUNDARY_WEIGHT` | Scale the boundary loss independently. Set to zero to skip boundary conditions. |
| `CHECKPOINT_PATH`, `CHECKPOINT_INTERVAL` | Final output file and number of steps between numbered snapshots. |
| `RESUME_CHECKPOINT`, `SEED` | Load a saved model or use `None` for fresh initialization. The seed controls PyTorch randomness. |

To fine-tune, set `RESUME_CHECKPOINT = ROOT / "outputs" / "run_01" / "physics.pt"` and `OPTIMIZER = "lbfgs"`. Changing the optimizer or loss weights keeps the model weights and resets optimizer history.

## Reproducible runs

- Fresh single-frame runs use the union of neighboring physical time intervals from all selected trajectories. Resumed runs retain the saved normalization.
- The trainer and benchmark share `LBFGS_MAX_ITER` and `LBFGS_TOLERANCE_CHANGE`. Restoring optimizer history keeps the current settings. New checkpoints verify grid and timestamp fingerprints. Legacy checkpoints print a warning when this check is unavailable.
- The joint training script uses continuity, momentum and temperature weights of 0.001, 0.002 and 0.001 for 40,000 Adam steps. L-BFGS then uses the weights in `config.py`. The BC weight comes from the config throughout.
- Disabled RBC equations record zero as a placeholder. With continuity alone the Taylor pass computes only dx and dy. Derivative BCs use autograd even within `torch.no_grad()`. Avoid `torch.inference_mode()` for those BCs.
- Run the synthetic tests with `uv run python -m unittest discover -s tests`. No HDF5 downloads are required for these tests.

[Back to project](../../README.md)
