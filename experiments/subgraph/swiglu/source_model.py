import sys
from pathlib import Path

import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
import numpy as np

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

SCENARIO_NAME = "swiglu"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3)
BATCH = 4
SEQ_LEN = 128
HIDDEN = 256
INTERMEDIATE = 640
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH}x{SEQ_LEN}x{HIDDEN}_ffn{INTERMEDIATE}"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = randn_tensor((BATCH, SEQ_LEN, HIDDEN), rng, dtype=NP_DTYPE)
    w_gate = randn_tensor((HIDDEN, INTERMEDIATE), rng, dtype=NP_DTYPE)
    w_up = randn_tensor((HIDDEN, INTERMEDIATE), rng, dtype=NP_DTYPE)
    w_down = randn_tensor((INTERMEDIATE, HIDDEN), rng, dtype=NP_DTYPE)
    return x, w_gate, w_up, w_down

def swiglu_block(x, w_gate, w_up, w_down):
    gate = mint_nn.silu(linear(x, w_gate))
    up = linear(x, w_up)
    fused = mint.mul(gate, up)
    return mint.add(x, linear(fused, w_down))

def workload(x, w_gate, w_up, w_down):
    return swiglu_block(x, w_gate, w_up, w_down)

def run_normal(*inputs):
    return workload(*inputs)
