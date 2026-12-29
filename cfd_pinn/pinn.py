import math
from dataclasses import dataclass

import torch

from .checkpoint import LEGACY_FIELDS, LEGACY_INPUTS
from .normalizer import Normalizer

class Sine(torch.nn.Module):
    def forward(self, x):
        return x.sin()


@dataclass
class Derivatives:
    """Physical fields and their derivatives, keyed by differentiation axes."""

    coords: torch.Tensor
    input_names: tuple[str, ...]
    field_names: tuple[str, ...]
    data: dict[tuple[str, ...], torch.Tensor]

    def get(self, field, wrt=()):
        return self.data[tuple(wrt)][:, self.field_names.index(field)]


class PINN(torch.nn.Module):
    def __init__(self, n_input : int, n_hidden : int, n_output : int, n_hidden_layers : int, normalizer : Normalizer,
                 activation='tanh', sine_first_layer_scale=4.0, *,
                 input_names=LEGACY_INPUTS, field_names=LEGACY_FIELDS):

        super().__init__()
        self.normalizer = normalizer
        self.input_names = tuple(input_names)
        self.field_names = tuple(field_names)
        if n_input != len(self.input_names) or n_output != len(self.field_names):
            raise ValueError("Network dimensions must match input and field names")

        self.activation = activation
        self.sine_first_layer_scale = sine_first_layer_scale
        activation_function = {'tanh': torch.nn.Tanh, 'sin': Sine}[activation]

        layers = [torch.nn.Linear(n_input, n_hidden), activation_function()]

        for _ in range(n_hidden_layers - 1):
            layers.extend([torch.nn.Linear(n_hidden, n_hidden), activation_function()])

        layers.append(torch.nn.Linear(n_hidden, n_output))

        self.network = torch.nn.Sequential(*layers)
        if activation == 'sin':
            for index, layer in enumerate(self.network):
                if isinstance(layer, torch.nn.Linear):
                    bound = math.sqrt(6 / layer.in_features)
                    if index == 0:
                        bound *= sine_first_layer_scale
                    torch.nn.init.uniform_(layer.weight, -bound, bound)
                    torch.nn.init.zeros_(layer.bias)

    @classmethod
    def from_simulation(cls, sim, **options):
        return cls(n_input=len(sim.input_names), n_output=len(sim.field_names),
                   input_names=sim.input_names, field_names=sim.field_names, **options)

    def forward(self, coords_physical : torch.Tensor) -> torch.Tensor:
        coords_normalized = self.normalizer.transform('coordinates', coords_physical)
        return self.network(coords_normalized)

    def predict_physical(self, coords_physical : torch.Tensor) -> torch.Tensor:
        prediction_normalized = self.forward(coords_physical)
        return self.normalizer.denormalize('fields', prediction_normalized)

    def forward_with_derivatives(self, coords, *, spatial_first_only=False):
        """Compute predictions, dx and dy, plus dt and the spatial Laplacian for full RBC."""

        normalizer = self.normalizer
        input_params = normalizer.parameters['coordinates']
        output_params = normalizer.parameters['fields']

        if input_params['mode'] != 'min_max' or output_params['mode'] != 'max_abs':
            raise ValueError('Manual derivatives require MIN_MAX coordinates and MAX_ABS fields')
        if coords.ndim != 2 or coords.shape[1] != len(self.input_names):
            raise ValueError(f'Expected coordinates {self.input_names}')

        values = normalizer.transform('coordinates', coords)

        # RBC diffusion uses only lap(u) = dxx(u) + dyy(u). Carrying the sum
        # through each linear layer saves one channel per point (4 instead of 5).
        # Continuity alone needs only dx and dy.
        axes = ("x", "y") if spatial_first_only else ("x", "y", "t")

        n_first = len(axes)

        columns = [self.input_names.index(axis) for axis in axes]
        scales = 2 / input_params['span'][columns]

        for index, layer in enumerate(self.network):
            if isinstance(layer, torch.nn.Linear):

                values = layer(values)

                if index == 0:
                    # For z = W @ normalized_coords + b, dz/dx = W[:, x_col] * 2 / span_x.
                    # The same rule holds for y and t. These slopes are constant across
                    # points, so compute them once and broadcast at the first activation
                    # instead of repeating the same matrix product for every point.
                    derivatives = (layer.weight[:, columns].T * scales[:, None])[:, None, :]
                else:
                    # Linear layers preserve the sum: lap(W @ a + b) = W @ lap(a).
                    # First derivatives use the same weights, and the bias drops out.
                    derivatives = derivatives @ layer.weight.T

            elif isinstance(layer, (torch.nn.Tanh, Sine)):
                input_first = derivatives[:n_first]

                if isinstance(layer, Sine):
                    slope = values.cos()
                    values = values.sin()
                    if not spatial_first_only:
                        curvature = -values
                else:
                    values = values.tanh()
                    slope = 1 - values.square()
                    if not spatial_first_only:
                        curvature = -2 * values * slope

                # Chain rule for first and second coordinate derivatives.
                first = slope * input_first
                if spatial_first_only:
                    derivatives = first
                    continue

                # Sum the chain rules for x and y only. Time is not a spatial axis.
                # lap(f(z)) = f'(z) * lap(z) + f''(z) * ((dz/dx)^2 + (dz/dy)^2)
                grad_sq = input_first[0].square() + input_first[1].square()

                laplacian = curvature * grad_sq

                # At the first activation (index 1), z is affine in x and y, so
                # lap(z) = 0. Only the curvature term contributes to lap(f(z)).
                if index != 1:
                    laplacian = laplacian + slope * derivatives[n_first]

                derivatives = torch.cat((first, laplacian.unsqueeze(0)), dim=0)

            else:
                raise TypeError(f'Unsupported layer: {type(layer).__name__}')

        # Data loss uses normalized predictions. PDEs use physical field units.
        # The input derivatives already account for coordinate normalization.

        scale = output_params['scale']
        derivatives = derivatives * scale

        data = {(): values * scale}
        for axis, tensor in zip(axes, derivatives[:n_first]):
            data[(axis,)] = tensor
        if not spatial_first_only:
            data[("lap",)] = derivatives[n_first]

        physical = Derivatives(
            coords=coords,
            input_names=self.input_names,
            field_names=self.field_names,
            data=data,
        )

        return values, physical


