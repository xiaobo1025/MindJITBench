from __future__ import annotations

import numpy as np
import mindspore as ms
from mindspore import Tensor

import source_model


MODEL_NAME = "vgg16"


def create_model():
    return source_model.VGG(
        arch="16",
        num_classes=1000,
        batch_norm=True,
        include_top=True,
        has_dropout=False,
        dtype=ms.float32,
        has_bias=True,
    )


def make_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
    return (Tensor(x, ms.float32),)
