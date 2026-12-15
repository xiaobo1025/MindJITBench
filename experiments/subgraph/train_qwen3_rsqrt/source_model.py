import gc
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

SCENARIO_NAME = "train_qwen3_rsqrt"
SUPPORTED_MODES = ("train",)
BATCH_SIZE = 1
SEQ_LEN = 4096
HIDDEN_SIZE = 1024
RMS_NORM_EPS = 1e-6
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH_SIZE}x{SEQ_LEN}x{HIDDEN_SIZE}_rsqrt_bwd"

def reclaim_device_cache():
    gc.collect()
    ms.ms_memory_recycle()
    try:
        ms.runtime.empty_cache()
    except RuntimeError:
        pass

def make_inputs(seed=0):
    rng = np.random.default_rng(seed if seed else 42)
    inputs_embeds = Tensor((rng.standard_normal((BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE)) * 0.02).astype(NP_DTYPE))
    return (inputs_embeds,)

def loss_fn(inputs_embeds):
    u = inputs_embeds.astype(ms.float32)
    v = (u * u).mean(-1, keepdim=True) + RMS_NORM_EPS
    return mint.rsqrt(v)

grad_fn = ms.value_and_grad(loss_fn, grad_position=(0,))

def train_step(inputs_embeds):
    loss, grads = grad_fn(inputs_embeds)
    return loss, grads[0]

def workload(inputs_embeds):
    return train_step(inputs_embeds)

def run_normal(*inputs):
    return workload(*inputs)
