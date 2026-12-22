# Rayleigh–Bénard PINN

A PyTorch network that reconstructs 2D velocity, pressure and buoyancy from position, time, and the Prandtl and Rayleigh numbers.

![DNS on the left and PINN predictions on the right for both velocity components, pressure and buoyancy](docs/assets/dns-vs-pinn-preview.webp)

*Checkpoint 43,000 · 100 training snapshots (50–149) · Intermediate frames use linear interpolation.*

[Download the full-resolution GIF (51 MB)](docs/assets/dns-vs-pinn.gif?raw=1)

```text
(x, y, t, Pr, Ra) → (ux, uy, p, b)
```

## Quick start

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` from the repository root.
Follow the [setup guide](docs/training/README.md) to prepare your HDF5 data and choose a checkpoint or a fresh run. Start training with `uv run python main.py`.

## Guides

- [Training and configuration](docs/training/README.md) — data layout, model settings, Adam, L-BFGS and checkpoints.
- [Benchmarking](docs/benchmarking/README.md) — measure step time and compare training with and without physics or boundary conditions.
- [Boundary conditions](cfd_pinn/physics/README.md) — set wall values, write gradient conditions and pair periodic boundaries.
- [Physics equations](docs/equations/README.md) — change PDE residuals and access field derivatives.
