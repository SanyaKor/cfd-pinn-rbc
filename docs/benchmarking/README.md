# Training benchmarks

[benchmark.py](../../benchmark.py) measures time per optimizer step. Each repeat starts from the same random initialization and a fresh optimizer. Warmup updates are discarded. The benchmark ignores `RESUME_CHECKPOINT` and saves no model weights.

## RTX A6000 results · 17 December 2026

Adam (lr = 0.001), 8 simulations in one batch, 100 frames (50–149), physics and BC enabled. Each run measured 10 steps after 3 excluded warmup steps, with one repeat.

| Hidden layers × width | Activation | Measured time for 10 steps | Mean time per step | Estimated time for 40,000 steps |
|---|---|---:|---:|---:|
| 3 × 64 | sin | 80.09 s | 8.009 s | 89.0 h |
| 3 × 64 | tanh | 77.64 s | 7.764 s | 86.3 h |
| 4 × 128 | tanh | 159.20 s | 15.920 s | 176.9 h |
| 4 × 128 | sin | 171.44 s | 17.144 s | 190.5 h |

Estimates assume constant step time and exclude warmup, checkpoint saves and L-BFGS. The 4 × 128 tanh label comes from the experiment notes and still needs verification against the server report.

## Run

Follow the [data setup](../training/README.md), then run from the repository root. Start with one simulation and a single frame to check the setup on CPU.

```bash
uv run python benchmark.py --device cpu --simulations 1 --batch-size 1 \
  --start-frame 50 --end-frame 50 --physics off --bc off --warmup 1 --epochs 2
```

For a full CUDA benchmark with eight distinct simulations and 100 frames, run:

```bash
uv run python benchmark.py --device cuda --optimizer adam \
  --start-frame 50 --end-frame 149 --simulations 8 --batch-size 8 \
  --physics on --bc on --warmup 3 --epochs 10 --repeats 3
```

Set `N_HIDDEN_LAYERS`, `N_HIDDEN`, `ACTIVATION` and `SINE_FIRST_LAYER_SCALE` in [config.py](../../config.py) to choose the network. The benchmark prints the architecture at startup and records all four settings under `model` in `report.json`.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--device` | `cuda` | Choose `cuda`, `cpu` or `mps`. |
| `--optimizer` | `adam` | Use `lbfgs` for L-BFGS with strong Wolfe line search. |
| `--start-frame`, `--end-frame` | `SNAPSHOT_INDICES` | Provide both bounds, inclusive. |
| `--simulations` | 8 | Number of distinct trajectories, from 1 to 12. |
| `--batch-size` | `SIMULATIONS_PER_BATCH` | Simulations processed together. Frames run sequentially. |
| `--physics`, `--bc` | `on`, `on` | Toggle PDE and boundary losses independently. Both off measures data-only training. |
| `--warmup`, `--epochs`, `--repeats` | 5, 20, 1 | Excluded steps, measured steps and independent repeats. Each must be positive. |
| `--output` | `outputs/benchmark_<timestamp>` | New directory for `report.json`. |

For one simulation, point `RBC_FILE` at a single prepared file. For multiple simulations, the script selects files in `samples/rbc/train/` named `rayleigh_benard_Rayleigh_1e{e}_Prandtl_{pr}.hdf5`. It selects exponents 6–9 for each Prandtl number in order (1, 2, 5). Eight simulations use all four exponents for Pr = 1 and 2.

## Read the report

- `summary.seconds_per_epoch` gives the median time per optimizer step across repeats. Timing includes training, synchronization and logging. It excludes data loading, normalization and warmup.
- `measurements[].closure_evaluations` counts calls that compute the loss and gradients. L-BFGS can make several calls per step plus one evaluation of the accepted model for metrics.
- To measure BC overhead, repeat the CUDA command with `--bc off` on an otherwise idle GPU. Keep everything else fixed. Compute `100 × (time_on / time_off − 1)` using the two median step times.

CUDA measurements include peak allocated and reserved bytes after warmup. Other devices report null for both. The field `seconds_per_closure_including_overhead` divides measured training time by the number of closure evaluations. This includes optimizer work, logging and the L-BFGS post-step evaluation. Use `seconds_per_epoch` for the whole optimizer step.

[Back to project](../../README.md)
