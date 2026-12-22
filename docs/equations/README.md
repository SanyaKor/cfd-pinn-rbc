# Physics equations

The [RBC equations](../../cfd_pinn/physics/rbc_equations.py) use horizontal velocity $u$ (`ux`), vertical velocity $v$ (`uy`), pressure $p$ and buoyancy $b$. Each code snippet computes the left-hand side of an equation whose target is zero.

The dimensionless viscosity and diffusivity depend on the Prandtl and Rayleigh numbers.

$$
\nu = \sqrt{\frac{\mathrm{Pr}}{\mathrm{Ra}}}, \qquad
\kappa = \frac{1}{\sqrt{\mathrm{Ra}\,\mathrm{Pr}}}
$$

```python
nu, kappa = batch.coefficients
```

[Batch preparation](../../cfd_pinn/data/batches.py) reads `Pr` and `Ra` from each simulation once. It repeats each coefficient for every point in that simulation, matching the order of the stacked coordinates. All frames reuse the same pair of tensors.

## 1. Continuity

The velocity field is divergence-free.

$$
\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0
$$

```python
dudx = derivatives.get("ux", ["x"])
dvdy = derivatives.get("uy", ["y"])

return dudx + dvdy
```

## 2. Horizontal momentum

The horizontal pressure gradient and viscous diffusion govern the acceleration of $u$.

$$
\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} + v \frac{\partial u}{\partial y} + \frac{\partial p}{\partial x} - \nu \left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right) = 0
$$

```python
u, v = derivatives.get("ux"), derivatives.get("uy")

dudt = derivatives.get("ux", ["t"])
dudx = derivatives.get("ux", ["x"])
dudy = derivatives.get("ux", ["y"])

dpdx = derivatives.get("p", ["x"])
dudxx = derivatives.get("ux", ["x", "x"])
dudyy = derivatives.get("ux", ["y", "y"])

momentum_x = dudt + u * dudx + v * dudy + dpdx - nu * (dudxx + dudyy)
```

## 3. Vertical momentum

Buoyancy drives vertical acceleration. Moving $b$ to the left gives the term $-b$. Both momentum components use the same `u` and `v` from the previous snippet.

$$
\frac{\partial v}{\partial t} + u \frac{\partial v}{\partial x} + v \frac{\partial v}{\partial y} + \frac{\partial p}{\partial y} - \nu \left(\frac{\partial^2 v}{\partial x^2} + \frac{\partial^2 v}{\partial y^2}\right) - b = 0
$$

```python
dvdt = derivatives.get("uy", ["t"])
dvdx = derivatives.get("uy", ["x"])
dvdy = derivatives.get("uy", ["y"])

dpdy = derivatives.get("p", ["y"])
dvdxx = derivatives.get("uy", ["x", "x"])
dvdyy = derivatives.get("uy", ["y", "y"])

b = derivatives.get("b")

momentum_y = dvdt + u * dvdx + v * dvdy + dpdy - nu * (dvdxx + dvdyy) - b
return momentum_x, momentum_y
```

## 4. Buoyancy transport

The flow advects $b$ and diffusion smooths it. This equation is stored under the `temperature` loss key.

$$
\frac{\partial b}{\partial t} + u \frac{\partial b}{\partial x} + v \frac{\partial b}{\partial y} - \kappa \left(\frac{\partial^2 b}{\partial x^2} + \frac{\partial^2 b}{\partial y^2}\right) = 0
$$

```python
dbdt = derivatives.get("b", ["t"])
dbdx = derivatives.get("b", ["x"])
dbdy = derivatives.get("b", ["y"])

ux = derivatives.get("ux")
uy = derivatives.get("uy")

dbdxx = derivatives.get("b", ["x", "x"])
dbdyy = derivatives.get("b", ["y", "y"])

return dbdt + ux * dbdx + uy * dbdy - kappa * (dbdxx + dbdyy)
```

## Taylor-mode derivatives

For the PDEs, [`forward_with_derivatives`](../../cfd_pinn/pinn.py) uses Taylor-mode differentiation to propagate field values and their derivatives through each layer. It tracks the first two derivative orders of the Taylor series along each spatial axis and the first order in time. This avoids repeated `torch.autograd.grad` calls for coordinate derivatives and lets `torch.compile` optimize the forward pass. Together, these changes can substantially speed up training. [Boundary conditions](../../cfd_pinn/physics/README.md) use a separate eager forward pass with `CacheGrad` when derivatives are needed.

**Reuse the precomputed derivatives when changing equations.** For a mixed derivative such as `xy`, compute it in [`forward_with_derivatives`](../../cfd_pinn/pinn.py) and store it under `data[("x", "y")]`. Then read it with `derivatives.get("ux", ["x", "y"])`.

## Editing equations

To add a uniform source of `0.01` to the right-hand side of the buoyancy transport equation, subtract it from the residual in `temperature_residual`.

```python
source = 0.01
return dbdt + ux * dbdx + uy * dbdy - kappa * (dbdxx + dbdyy) - source
```

Use `derivatives.get("b")` for values and `derivatives.get("b", ["x", "x"])` for the second x-derivative. The forward pass provides `x`, `y`, `t`, `xx` and `yy` derivatives in physical units. Keep the existing residual groups (`continuity`, `momentum`, `temperature`) to reuse the training loop.

[Back to project](../../README.md)
