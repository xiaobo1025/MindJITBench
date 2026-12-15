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

SCENARIO_NAME = "senet_block"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4, 5, 6, 7, 8)
BATCH = 4
CHANNELS = 32
HEIGHT = 28
WIDTH = 28
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH}x{CHANNELS}x{HEIGHT}x{WIDTH}_se"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = randn_tensor((BATCH, CHANNELS, HEIGHT, WIDTH), rng, dtype=NP_DTYPE)
    w1 = randn_tensor((CHANNELS, CHANNELS, 3, 3), rng, dtype=NP_DTYPE)
    b1 = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    w2 = randn_tensor((CHANNELS, CHANNELS, 3, 3), rng, dtype=NP_DTYPE)
    b2 = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    w_skip = randn_tensor((CHANNELS, CHANNELS, 1, 1), rng, dtype=NP_DTYPE)
    b_skip = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    fc1 = randn_tensor((CHANNELS, CHANNELS // 4), rng, dtype=NP_DTYPE)
    fc2 = randn_tensor((CHANNELS // 4, CHANNELS), rng, dtype=NP_DTYPE)
    return x, w1, b1, w2, b2, w_skip, b_skip, fc1, fc2

def senet_block(x, w1, b1, w2, b2, w_skip, b_skip, fc1, fc2):
    skip = conv2d(x, w_skip, b_skip, padding=0)
    main = mint_nn.relu(conv2d(x, w1, b1, padding=1))
    main = conv2d(main, w2, b2, padding=1)
    merged = mint.add(main, skip)
    squeezed = global_avg_2d(merged)
    excite = mint_nn.relu(linear(squeezed, fc1))
    excite = mint_nn.sigmoid(linear(excite, fc2))
    scaled = mint.mul(merged, expand_channel_weights(excite))
    return mint_nn.relu(scaled)

def workload(x, w1, b1, w2, b2, w_skip, b_skip, fc1, fc2):
    return senet_block(x, w1, b1, w2, b2, w_skip, b_skip, fc1, fc2)

def run_normal(*inputs):
    return workload(*inputs)
