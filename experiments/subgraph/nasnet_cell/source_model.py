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

SCENARIO_NAME = "nasnet_cell"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
BATCH = 4
CHANNELS = 32
HEIGHT = 28
WIDTH = 28
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH}x{CHANNELS}x{HEIGHT}x{WIDTH}_nasnet"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = randn_tensor((BATCH, CHANNELS, HEIGHT, WIDTH), rng, dtype=NP_DTYPE)
    w1 = randn_tensor((24, CHANNELS, 3, 3), rng, dtype=NP_DTYPE)
    b1 = bias_tensor(24, rng, dtype=NP_DTYPE)
    w2 = randn_tensor((24, CHANNELS, 5, 5), rng, dtype=NP_DTYPE)
    b2 = bias_tensor(24, rng, dtype=NP_DTYPE)
    w3 = randn_tensor((16, CHANNELS, 1, 1), rng, dtype=NP_DTYPE)
    b3 = bias_tensor(16, rng, dtype=NP_DTYPE)
    w4 = randn_tensor((16, CHANNELS, 3, 3), rng, dtype=NP_DTYPE)
    b4 = bias_tensor(16, rng, dtype=NP_DTYPE)
    proj = randn_tensor((CHANNELS, 24 + 24 + 16 + 16, 1, 1), rng, dtype=NP_DTYPE)
    proj_b = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    return x, w1, b1, w2, b2, w3, b3, w4, b4, proj, proj_b

def nasnet_cell(x, w1, b1, w2, b2, w3, b3, w4, b4, proj, proj_b):
    branch1 = mint_nn.relu(conv2d(x, w1, b1, padding=1))
    branch2 = mint_nn.relu(conv2d(x, w2, b2, padding=2))
    branch3 = mint_nn.relu(conv2d(x, w3, b3, padding=0))
    branch4 = mint_nn.relu(conv2d(x, w4, b4, padding=1))
    merged = mint.cat((branch1, branch2, branch3, branch4), dim=1)
    projected = conv2d(merged, proj, proj_b, padding=0)
    return mint.add(x, projected)

def workload(x, w1, b1, w2, b2, w3, b3, w4, b4, proj, proj_b):
    return nasnet_cell(x, w1, b1, w2, b2, w3, b3, w4, b4, proj, proj_b)

def run_normal(*inputs):
    return workload(*inputs)
