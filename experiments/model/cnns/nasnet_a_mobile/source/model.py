from __future__ import annotations

import numpy as np
import mindspore as ms
from mindspore import Tensor

from vision_models import NASNetAMobile


MODEL_NAME = "nasnet_a_mobile"


def create_model():
    return NASNetAMobile(num_classes=1000)


def make_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
    return (Tensor(x, ms.float32),)
