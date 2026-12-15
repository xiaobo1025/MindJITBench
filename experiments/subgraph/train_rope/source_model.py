import sys
from pathlib import Path

import mindspore as ms
import mindspore.mint as mint
import numpy as np
from mindspore import Tensor

THIS_FILE = Path(__file__).resolve()
THIS_DIR = THIS_FILE.parent
EXAMPLES_DIR = THIS_FILE.parents[1]
BENCHMARKS_DIR = THIS_FILE.parents[2]
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from graph_ops import (
    bias_tensor,
    conv2d,
    expand_channel_weights,
    global_avg_2d,
    global_max_2d,
    int_tensor,
    layer_norm,
    linear,
    randn_tensor,
)

SCENARIO_NAME = "train_rope"
SUPPORTED_MODES = ("train",)
SHAPE = (4, 4096)
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{SHAPE[0]}x{SHAPE[1]}_bwd"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = Tensor(rng.standard_normal(SHAPE).astype(NP_DTYPE))
    cos = Tensor(rng.uniform(-1.0, 1.0, size=SHAPE).astype(NP_DTYPE))
    sin = Tensor(rng.uniform(-1.0, 1.0, size=SHAPE).astype(NP_DTYPE))
    return x, cos, sin

def apply_rotary_embedding(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = mint.split(x, half, dim=-1)
    rotated = mint.cat((mint.neg(x2), x1), dim=-1)
    return mint.add(mint.mul(x, cos), mint.mul(rotated, sin))

def forward_workload(x, cos, sin):
    return apply_rotary_embedding(x, cos, sin)

def loss_fn(x, cos, sin):
    out = forward_workload(x, cos, sin)
    return mint.mean(out.astype(ms.float32))

grad_fn = ms.value_and_grad(loss_fn, grad_position=(0,))

def train_step(x, cos, sin):
    return grad_fn(x, cos, sin)

def workload(x, cos, sin):
    return train_step(x, cos, sin)

def run_normal(*inputs):
    return workload(*inputs)
