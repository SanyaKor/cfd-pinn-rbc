import math
import torch
from .normalizer import Normalizer
from .derivatives import Derivatives

class Sine(torch.nn.Module):
    def forward(self, x):
        return x.sin()


class PINN(torch.nn.Module):
    def __init__(self, n_input : int, n_hidden : int, n_output : int, n_hidden_layers : int, normalizer : Normalizer,
                 activation='tanh', sine_first_layer_scale=4.0):

        super().__init__()
        self.normalizer = normalizer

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

    def forward(self, coords_physical : torch.Tensor) -> torch.Tensor:
        coords_normalized = self.normalizer.transform('coordinates', coords_physical)
        return self.network(coords_normalized)

    def predict_physical(self, coords_physical : torch.Tensor) -> torch.Tensor:
        prediction_normalized = self.forward(coords_physical)
        return self.normalizer.denormalize('fields', prediction_normalized)

    def forward_with_derivatives(self, coords):
        """Compute predictions and dx, dy, dt, dxx, dyy for RBC physics."""

        normalizer = self.normalizer
        input_params = normalizer.parameters['coordinates']
        output_params = normalizer.parameters['fields']

        if input_params['mode'] != 'min_max' or output_params['mode'] != 'max_abs':
            raise ValueError('Manual derivatives require MIN_MAX coordinates and MAX_ABS fields')
        if coords.ndim != 2 or coords.shape[1] != 5:
            raise ValueError('Expected coordinates [x, y, t, Pr, Ra]')

        values = normalizer.transform('coordinates', coords)

        # Channels: dx, dy, dt, dxx, dyy. Second input derivatives are zero.
        seed = coords.new_zeros((5, 5))
        axes = torch.arange(3, device=coords.device)
        seed[axes, axes] = 2 / input_params['span'][:3]
        derivatives = seed[:, None, :].expand(-1, len(coords), -1)

        for layer in self.network:
            if isinstance(layer, torch.nn.Linear):

                values = layer(values)
                # Every derivative order uses the same weights, without bias.
                derivatives = derivatives @ layer.weight.T

            elif isinstance(layer, (torch.nn.Tanh, Sine)):
                input_first = derivatives[:3]
                input_second = derivatives[3:]
                if isinstance(layer, Sine):
                    slope = values.cos()
                    values = values.sin()
                    curvature = -values
                else:
                    values = values.tanh()
                    slope = 1 - values.square()
                    curvature = -2 * values * slope

                # Chain rule for first and second coordinate derivatives.
                first = slope * input_first
                second = slope * input_second + curvature * input_first[:2].square()
                derivatives = torch.cat((first, second), dim=0)

            else:
                raise TypeError(f'Unsupported layer: {type(layer).__name__}')

        if values.shape[1] != 4:
            raise ValueError('Expected output fields [ux, uy, p, b]')

        # Data loss uses normalized predictions. PDEs use physical field units.
        # Input scaling was already included in seed, so only output scaling remains.

        scale = output_params['scale']
        physical = Derivatives(
            coords=coords,
            values=values * scale,
            first=derivatives[:3] * scale,
            second=derivatives[3:] * scale,
        )

        return values, physical


