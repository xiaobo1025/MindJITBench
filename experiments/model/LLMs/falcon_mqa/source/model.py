from __future__ import annotations

import numpy as np
import mindspore as ms
from mindspore import Tensor

from transformer_models import falcon_mqa


MODEL_NAME = "falcon_mqa"


def create_model():
    return falcon_mqa()


def make_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    input_ids = Tensor(rng.integers(0, 4096, size=(1, 128), dtype=np.int32), ms.int32)
    attention_mask = Tensor(np.ones((1, 128), np.bool_), ms.bool_)
    return input_ids, attention_mask
