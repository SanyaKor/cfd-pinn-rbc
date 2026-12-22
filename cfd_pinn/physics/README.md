# Boundary conditions

## Supported types

| Type | Use |
|---|---|
| `ValueCondition` | Fixed field value (Dirichlet) |
| `FunctionCondition` | Custom equation, including Neumann, Robin and coupled conditions |
| `PeriodicCondition` | Matching values or derivatives across paired boundaries |

## Examples

Each example is one entry in `boundaries.add_many([...])` inside [create_boundaries(points)](rbc_boundaries.py). Import the condition classes you use from [boundary_conditions.py](boundary_conditions.py).

### 1. ValueCondition

Set buoyancy to zero at the top wall (Dirichlet).

$$
b(x,1,t) = 0
$$

```python
(
    ValueCondition,
    dict(
        boundary=Boundary.TOP,
        coordinates=points[Boundary.TOP],
        field="b",
        value=0.0
    )
),
```

### 2. FunctionCondition

To insulate the top wall, replace example 1 with a zero vertical buoyancy gradient (Neumann).

$$
\frac{\partial b}{\partial y}(x,1,t) = 0
$$

```python
(
    FunctionCondition,
    dict(
        boundary=Boundary.TOP,
        coordinates=points[Boundary.TOP],
        function=lambda prediction, d: d.get("b", ["y"])
    )
),
```

### 3. PeriodicCondition

For each field $f \in \{u_x, u_y, p, b\}$, match its value and first x-derivative at the left and right walls.

$$
f(0,y,t) = f(4,y,t)
$$

$$
\frac{\partial f}{\partial x}(0,y,t) = \frac{\partial f}{\partial x}(4,y,t)
$$

```python
(
    PeriodicCondition,
    dict(
        boundary=Boundary.LEFT,
        coordinates=points[Boundary.LEFT],
        paired_boundary=Boundary.RIGHT,
        paired_coordinates=points[Boundary.RIGHT],
        periodic_fields=fields,
        derivative_orders=((), ("x",))
    )
),
```

- Pair points row by row. Left and right arrays must have the same shape and matching `(y, t)` in the same order.
- Use `periodic_fields=("b",)` for buoyancy alone. Set `derivative_orders=((),)` for values, `(("x",),)` for x-derivatives, or `((), ("x",))` for both. Periodic derivatives use the same coordinate direction on both sides.

## Writing boundary equations

Write $A = B$ as a residual $A - B$. The callback receives physical predictions of shape `[N, 4]` in the field order from the loader and a [CacheGrad](cache_grad.py) instance `d`. Return one residual per point, typically shape `[N]`. Leave squaring and averaging to the loss function.

| Equation | Callback |
|---|---|
| $\partial_y b = 0.2$ | `lambda pred, d: d.get("b", ["y"]) - 0.2` |
| $b + 0.1\,\partial_y b = 1$ | `lambda pred, d: d.get("b") + 0.1 * d.get("b", ["y"]) - 1.0` |
| $\partial_x u_x + \partial_y u_y = 0$ | `lambda pred, d: d.get("ux", ["x"]) + d.get("uy", ["y"])` |

For an **outward normal derivative**, use `-dx` on the left, `+dx` on the right, `-dy` at the bottom and `+dy` at the top.

## Values and gradients

| Expression | Meaning |
|---|---|
| `d.get("b")` or `pred[:, 3]` | Buoyancy |
| `d.get("ux", ["y"])` | Vertical derivative of horizontal velocity |
| `d.get("p", ["t"])` | Time derivative of pressure |
| `d.get("b", ["x", "x"])` | Second x-derivative |
| `d.get("b", ["x", "y"])` | Mixed derivative, first x then y |

Pass axes as a list or tuple. A bare string such as `"x"` raises an error. Higher orders are computed recursively. Keep gradients enabled and avoid `detach()` in callbacks.

## Boundary labels and caching

The [loader](../data/loader.py) calls it once per frame and supplies wall points as `(x, y, t)`. The simulation adds `Pr` and `Ra` automatically.

`boundary` tells the trainer which conditions share a forward pass and derivative cache. Use the same label and identical points for all conditions on one wall.

| Label | Location | Points |
|---|---|---|
| `Boundary.BOTTOM` | y = 0 | `points[Boundary.BOTTOM]` |
| `Boundary.TOP` | y = 1 | `points[Boundary.TOP]` |
| `Boundary.LEFT` | x = 0 | `points[Boundary.LEFT]` |
| `Boundary.RIGHT` | x = 4 | `points[Boundary.RIGHT]` |

For example, two equations on `Boundary.TOP` can reuse the same cached derivative. An equation on `Boundary.BOTTOM` uses a separate forward pass and cache. Periodic pairs are grouped separately and share one forward pass across both sides.

Use `FunctionCondition` for equations that need derivatives. The trainer uses the condition type to decide whether to create a shared `CacheGrad` for the wall. A wall with only `ValueCondition` entries skips the cache. A periodic pair uses the cache when `derivative_orders` includes a derivative.

For example, the first call to `d.get("b", ["x"])` caches all first derivatives of `b`. Another condition on the same wall can then read `d.get("b", ["y"])` without a second autograd call. The cache lasts for one forward pass.

## Batching and loss

- Keep condition order and point counts fixed across frames.
- Each condition contributes its mean squared residual. A periodic condition averages across points, fields and orders together. The trainer sums condition losses per simulation and applies `BOUNDARY_WEIGHT` from [config.py](../../config.py). Set it to zero to skip BC evaluation.
