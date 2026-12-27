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
        """Compute predictions and dx, dy, dt, dxx, dyy for RBC physics."""

        normalizer = self.normalizer
        input_params = normalizer.parameters['coordinates']
        output_params = normalizer.parameters['fields']

        if input_params['mode'] != 'min_max' or output_params['mode'] != 'max_abs':
            raise ValueError('Manual derivatives require MIN_MAX coordinates and MAX_ABS fields')
        if coords.ndim != 2 or coords.shape[1] != len(self.input_names):
            raise ValueError(f'Expected coordinates {self.input_names}')

        values = normalizer.transform('coordinates', coords)

        # Taylor channels are dx, dy, dt, dxx, dyy regardless of input column order.
        spatial = ("x", "y")
        axes = spatial if spatial_first_only else spatial + ("t",)
        n_first = len(axes)
        n_second = 0 if spatial_first_only else len(spatial)
        derivatives = coords.new_zeros((n_first + n_second, len(self.input_names)))
        for row, axis in enumerate(axes):
            column = self.input_names.index(axis)
            derivatives[row, column] = 2 / input_params['span'][column]
        derivatives = derivatives[:, None, :].expand(-1, len(coords), -1)

        for layer in self.network:
            if isinstance(layer, torch.nn.Linear):

                values = layer(values)
                # Every derivative order uses the same weights, without bias.
                derivatives = derivatives @ layer.weight.T

            elif isinstance(layer, (torch.nn.Tanh, Sine)):
                input_first = derivatives[:n_first]
                input_second = derivatives[n_first:]
                if isinstance(layer, Sine):
                    slope = values.cos()
                    values = values.sin()
                    if n_second:
                        curvature = -values
                else:
                    values = values.tanh()
                    slope = 1 - values.square()
                    if n_second:
                        curvature = -2 * values * slope

                # Chain rule for first and second coordinate derivatives.
                first = slope * input_first
                if not n_second:
                    derivatives = first
                    continue
                second = slope * input_second + curvature * input_first[:n_second].square()
                derivatives = torch.cat((first, second), dim=0)

            else:
                raise TypeError(f'Unsupported layer: {type(layer).__name__}')

        # Data loss uses normalized predictions. PDEs use physical field units.
        # The input derivatives already account for coordinate normalization.

        scale = output_params['scale']
        derivatives = derivatives * scale
        data = {(): values * scale}
        for axis, tensor in zip(axes, derivatives[:n_first]):
            data[(axis,)] = tensor
        for axis, tensor in zip(spatial, derivatives[n_first:]):
            data[(axis, axis)] = tensor

        physical = Derivatives(
            coords=coords,
            input_names=self.input_names,
            field_names=self.field_names,
            data=data,
        )

        return values, physical


