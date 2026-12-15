from __future__ import annotations

import sys
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import Tensor

WORKLOAD_NAME = "alexnet"
MODEL_NAME = "alexnet"

_MINDBENCH_ROOT = Path(__file__).resolve().parents[3]
if str(_MINDBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_MINDBENCH_ROOT))

from common.torchbench_port.models.vision import AlexNet


def create_model():
    return AlexNet(num_classes=1000)


def make_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    inputs = rng.standard_normal((2, 3, 224, 224)).astype(np.float32)
    return (Tensor(inputs, ms.float32),)
