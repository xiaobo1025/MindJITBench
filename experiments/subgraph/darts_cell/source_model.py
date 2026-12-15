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

SCENARIO_NAME = "darts_cell"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
BATCH = 4
CHANNELS = 32
HEIGHT = 28
WIDTH = 28
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH}x{CHANNELS}x{HEIGHT}x{WIDTH}_darts"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x0 = randn_tensor((BATCH, CHANNELS, HEIGHT, WIDTH), rng, dtype=NP_DTYPE)
    x1 = randn_tensor((BATCH, CHANNELS, HEIGHT, WIDTH), rng, dtype=NP_DTYPE)
    w0 = randn_tensor((CHANNELS, CHANNELS, 3, 3), rng, dtype=NP_DTYPE)
    b0 = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    w1 = randn_tensor((CHANNELS, CHANNELS, 3, 3), rng, dtype=NP_DTYPE)
    b1 = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    w2 = randn_tensor((CHANNELS, CHANNELS, 1, 1), rng, dtype=NP_DTYPE)
    b2 = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    w3 = randn_tensor((CHANNELS, CHANNELS, 5, 5), rng, dtype=NP_DTYPE)
    b3 = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    proj = randn_tensor((CHANNELS, CHANNELS * 2, 1, 1), rng, dtype=NP_DTYPE)
    proj_b = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    return x0, x1, w0, b0, w1, b1, w2, b2, w3, b3, proj, proj_b

def darts_cell(x0, x1, w0, b0, w1, b1, w2, b2, w3, b3, proj, proj_b):
    node2 = mint.add(mint_nn.relu(conv2d(x0, w0, b0, padding=1)), mint_nn.relu(conv2d(x1, w1, b1, padding=1)))
    node3 = mint.add(mint_nn.relu(conv2d(x0, w2, b2, padding=0)), mint_nn.relu(conv2d(x1, w3, b3, padding=2)))
    merged = mint.cat((node2, node3), dim=1)
    return conv2d(merged, proj, proj_b, padding=0)

def workload(x0, x1, w0, b0, w1, b1, w2, b2, w3, b3, proj, proj_b):
    return darts_cell(x0, x1, w0, b0, w1, b1, w2, b2, w3, b3, proj, proj_b)

def run_normal(*inputs):
    return workload(*inputs)
