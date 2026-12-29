import torch
from enum import Enum

class Mode(Enum):
    MIN_MAX = 'min_max'
    MAX_ABS = 'max_abs'
    LOG10_MIN_MAX = 'log10_min_max'


class Normalizer:
    def __init__(self):
        self.parameters = {}

    @staticmethod
    def _log_columns(parameters):
        # Earlier experiment checkpoints stored a single column.
        if "log10_column" in parameters:
            return (parameters["log10_column"],)
        return parameters.get("log10_columns", ())

    @staticmethod
    def _map_columns(tensor, columns, fn):
        if not columns:
            return tensor
        # Apply the function only to selected inputs, including when x or y is zero.
        parts = []
        start = 0
        for i in columns:
            parts.extend((tensor[..., start:i], fn(tensor[..., i:i+1])))
            start = i + 1
        parts.append(tensor[..., start:])
        return torch.cat(parts, dim=-1)

    def fit(self, name, tensor, mode, *, names=None, overrides=None):
        """Fit one default mode, optionally overriding individual named columns."""
        mode = Mode(mode)
        log_columns, abs_columns = (), []
        if overrides:
            if names is None or tensor.ndim != 2 or len(names) != tensor.shape[1] or len(set(names)) != len(names):
                raise ValueError("Provide one unique name per column")
            unknown = set(overrides).difference(names)
            if unknown:
                raise ValueError(f"Unknown normalization columns: {sorted(unknown)}")
            modes = tuple(Mode(overrides.get(key, mode)) for key in names)
            if len(set(modes)) == 1:
                mode = modes[0]
            else:
                mode = Mode.MIN_MAX
                log_columns = tuple(i for i, m in enumerate(modes) if m == Mode.LOG10_MIN_MAX)
                abs_columns = [i for i, m in enumerate(modes) if m == Mode.MAX_ABS]

        if mode == Mode.MAX_ABS:
            self.parameters[name] = {
                'mode': mode.value,
                'scale': tensor.abs().max(dim=0).values.clamp_min(1e-6)
            }
            return

        if mode == Mode.LOG10_MIN_MAX or log_columns:
            values = tensor[..., list(log_columns)] if log_columns else tensor
            if not torch.all(values > 0):
                raise ValueError("Log10 requires positive values")
            tensor = self._map_columns(tensor, log_columns, torch.log10) if log_columns else tensor.log10()

        minimum = tensor.min(dim=0).values
        maximum = tensor.max(dim=0).values
        if abs_columns:
            # MinMax on [-scale, scale] is equivalent to x / scale.
            scale = tensor[:, abs_columns].abs().amax(dim=0).clamp_min(1e-6)
            minimum[abs_columns] = -scale
            maximum[abs_columns] = scale

        self.parameters[name] = {
            'mode': mode.value,
            'min': minimum,
            'span': (maximum - minimum).clamp_min(1e-6)
        }
        if log_columns:
            self.parameters[name]["log10_columns"] = log_columns

    def fit_transform(self, name, tensor, mode, *, names=None, overrides=None):
        self.fit(name, tensor, mode, names=names, overrides=overrides)
        return self.transform(name, tensor)

    def fit_simulations(self, simulations):
        bounds, scales = [], []
        for sim in simulations:
            low, high = torch.aminmax(sim.grid, dim=0)
            times = sim.time
            if sim.time_bounds is not None:
                if sim.time_bounds[1] <= sim.time_bounds[0]:
                    raise ValueError("Single-frame scaling requires distinct neighboring timestamps")
                times = times.new_tensor(sim.time_bounds)

            limits = {"x": (low[0], high[0]), "y": (low[1], high[1]), "t": (times.min(), times.max())}
            params = sim.grid.new_tensor(list(sim.parameters.values()))
            for i in (0, 1):
                axes = torch.stack([limits[name][i] for name in sim.axes])
                bounds.append(torch.cat((axes, params)))

            low, high = torch.aminmax(sim.fields.flatten(0, 1), dim=0)
            scales.append(torch.maximum(-low, high))

        names = simulations[0].input_names
        self.fit(
            "coordinates", torch.stack(bounds), Mode.MIN_MAX,
            names=names,
            overrides={key: Mode.LOG10_MIN_MAX for key in ("Ra", "Pr") if key in names},
        )
        self.fit("fields", torch.stack(scales), Mode.MAX_ABS)

    def transform(self, name, tensor):

        parameters = self._get_parameters(name)
        mode = Mode(parameters['mode'])

        # x = log10(x)
        if mode == Mode.LOG10_MIN_MAX:
            tensor = tensor.log10()
        else:
            tensor = self._map_columns(tensor, self._log_columns(parameters), torch.log10)

        #           x - xmin
        # x = 2 * ------------- - 1
        #          xmax - xmin
        if mode in (Mode.MIN_MAX, Mode.LOG10_MIN_MAX):
            return 2.0 * (tensor - parameters['min']) / parameters['span'] - 1.0

        #        x
        # x = --------
        #      max|x|
        if mode == Mode.MAX_ABS:
            return tensor / parameters['scale']

        raise ValueError(f'Unsupported normalization mode: {mode}')

    def denormalize(self, name, tensor):

        parameters = self._get_parameters(name)
        mode = Mode(parameters['mode'])

        if mode in (Mode.MIN_MAX, Mode.LOG10_MIN_MAX):

            tensor = (tensor + 1.0) * parameters['span'] / 2.0 + parameters['min']

            if mode == Mode.LOG10_MIN_MAX:
                return 10.0 ** tensor
            return self._map_columns(tensor, self._log_columns(parameters), lambda x: 10.0 ** x)

        if mode == Mode.MAX_ABS:
            return tensor * parameters['scale']

        raise ValueError(f'Unsupported normalization mode: {mode}')

    def _get_parameters(self, name):
        if name not in self.parameters:
            raise KeyError(f'Normalization parameters for {name!r} not found')
        return self.parameters[name]

    def to(self, device=None, *, dtype=None) -> None:
        for parameters in self.parameters.values():
            for name, value in parameters.items():
                if isinstance(value, torch.Tensor):
                    parameters[name] = value.to(device=device, dtype=dtype)
