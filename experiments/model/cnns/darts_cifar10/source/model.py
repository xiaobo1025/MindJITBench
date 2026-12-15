from __future__ import annotations

import numpy as np
import mindspore as ms
from mindspore import Tensor

from vision_models import DARTSCifar10


MODEL_NAME = "darts_cifar10"


def create_model():
    return DARTSCifar10(num_classes=10)


def make_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, 3, 32, 32)).astype(np.float32)
    return (Tensor(x, ms.float32),)
