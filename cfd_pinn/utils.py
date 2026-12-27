import os
from enum import Enum, auto

import torch


class Precision(Enum):
    FP32 = auto()
    FP64 = auto()
    FP64_EMULATED = auto()


def setup_precision(precision: Precision) -> None:
    dtype = torch.float32 if precision == Precision.FP32 else torch.float64
    emulated = precision == Precision.FP64_EMULATED

    torch.set_default_dtype(dtype)

    os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1" if emulated else "0"

    if emulated:
        os.environ["CUBLAS_EMULATION_STRATEGY"] = "eager"
    else:
        os.environ.pop("CUBLAS_EMULATION_STRATEGY", None)
