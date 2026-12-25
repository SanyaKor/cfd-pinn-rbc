# Rayleigh–Bénard PINN

A PyTorch network that reconstructs 2D velocity, pressure and buoyancy from position, time, and the Prandtl and Rayleigh numbers.

https://github.com/user-attachments/assets/eeb2e4dc-5af0-4070-9835-acad1c25c613

*Checkpoint 43,000 · 100 training snapshots (50–149) · Intermediate frames use linear interpolation.*

```text
(x, y, t, Pr, Ra) → (ux, uy, p, b)
```

## Quick start

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` from the repository root.
Follow the [setup guide](docs/training/README.md) to prepare your HDF5 data and choose a checkpoint or a fresh run. Start training with `uv run python main.py`.

## Pretrained model

[Release v0.1.0](https://github.com/SanyaKor/cfd-pinn-rbc/releases/tag/v0.1.0) includes the **4×128 sine PINN** shown above. It trained on one simulation (`Ra = 10^6`, `Pr = 1`) for 40,000 Adam steps followed by 3,000 L-BFGS steps, using data, physics and boundary losses.

The mean relative L2 error across `ux`, `uy`, `p` and `b` was **2.71% on training frames 50–149**.

The training trajectory comes from Polymathic AI’s [The Well — Rayleigh–Bénard Convection](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard) dataset on Hugging Face.

[Inference weights](https://github.com/SanyaKor/cfd-pinn-rbc/releases/download/v0.1.0/rbc_4x128_sin_physics_bc_43000_inference.pt) · [Full training checkpoint](https://github.com/SanyaKor/cfd-pinn-rbc/releases/download/v0.1.0/joint_4x128_sin_epoch43000.pt) · [DNS data](https://github.com/SanyaKor/cfd-pinn-rbc/releases/download/v0.1.0/rayleigh_benard_Rayleigh_1e6_Prandtl_1.hdf5) · [Metadata](https://github.com/SanyaKor/cfd-pinn-rbc/releases/download/v0.1.0/rayleigh_benard_Rayleigh_1e6_Prandtl_1.json)

<details>
<summary>Run inference without downloading the dataset</summary>

Save the inference weights in `outputs/` and run this example from the repository root. Use physical time for `t`, not the frame index.

```python
import torch
from cfd_pinn.normalizer import Normalizer
from cfd_pinn.pinn import PINN

path = "outputs/rbc_4x128_sin_physics_bc_43000_inference.pt"
saved = torch.load(path, map_location="cpu", weights_only=True)
normalizer = Normalizer()
normalizer.parameters = saved["normalizer"]
model = PINN(**saved["model_config"], normalizer=normalizer)
model.load_state_dict(saved["model"])
model.eval()

coords = torch.tensor([[2.0, 0.5, 25.0, 1.0, 1e6]])  # x, y, t, Pr, Ra
with torch.inference_mode():
    ux, uy, p, b = model.predict_physical(coords)[0].tolist()
print(ux, uy, p, b)
```

</details>

## Guides

- [Training and configuration](docs/training/README.md) — data layout, model settings, Adam, L-BFGS and checkpoints.
- [Benchmarking](docs/benchmarking/README.md) — measure step time and compare training with and without physics or boundary conditions.
- [Boundary conditions](cfd_pinn/physics/README.md) — set wall values, write gradient conditions and pair periodic boundaries.
- [Physics equations](docs/equations/README.md) — change PDE residuals and access field derivatives.
