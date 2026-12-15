from __future__ import annotations

import numpy as np
import mindspore as ms
from mindspore import Tensor

from transformer_models import t5_geglu


MODEL_NAME = "t5_geglu"


def create_model():
    return t5_geglu()


def make_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    input_ids = Tensor(rng.integers(0, 4096, size=(1, 128), dtype=np.int32), ms.int32)
    attention_mask = Tensor(np.ones((1, 128), np.bool_), ms.bool_)
    decoder_input_ids = Tensor(rng.integers(0, 4096, size=(1, 128), dtype=np.int32), ms.int32)
    decoder_attention_mask = Tensor(np.ones((1, 128), np.bool_), ms.bool_)
    return input_ids, attention_mask, decoder_input_ids, decoder_attention_mask
