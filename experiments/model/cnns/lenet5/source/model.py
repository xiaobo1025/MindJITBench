from __future__ import annotations

import numpy as np
import mindspore as ms
from mindspore import Tensor

import source_model


MODEL_NAME = "lenet5"


def create_model():
    return source_model.LeNet5(num_classes=10, channel=3, image_size=224, dtype=ms.float32)


def make_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
    return (Tensor(x, ms.float32),)
