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

SCENARIO_NAME = "cbam_block"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4, 5, 6)
BATCH = 4
CHANNELS = 32
HEIGHT = 28
WIDTH = 28
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH}x{CHANNELS}x{HEIGHT}x{WIDTH}_cbam"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = randn_tensor((BATCH, CHANNELS, HEIGHT, WIDTH), rng, dtype=NP_DTYPE)
    w = randn_tensor((CHANNELS, CHANNELS, 3, 3), rng, dtype=NP_DTYPE)
    b = bias_tensor(CHANNELS, rng, dtype=NP_DTYPE)
    fc1 = randn_tensor((CHANNELS, CHANNELS // 4), rng, dtype=NP_DTYPE)
    fc2 = randn_tensor((CHANNELS // 4, CHANNELS), rng, dtype=NP_DTYPE)
    spatial_w = randn_tensor((1, 2, 3, 3), rng, dtype=NP_DTYPE)
    spatial_b = bias_tensor(1, rng, dtype=NP_DTYPE)
    return x, w, b, fc1, fc2, spatial_w, spatial_b

def cbam_block(x, w, b, fc1, fc2, spatial_w, spatial_b):
    features = mint_nn.relu(conv2d(x, w, b, padding=1))
    avg_pool = global_avg_2d(features)
    max_pool = global_max_2d(features)
    avg_hidden = mint_nn.relu(linear(avg_pool, fc1))
    max_hidden = mint_nn.relu(linear(max_pool, fc1))
    avg_gate = linear(avg_hidden, fc2)
    max_gate = linear(max_hidden, fc2)
    channel_gate = mint_nn.sigmoid(mint.add(avg_gate, max_gate))
    channel_refined = mint.mul(features, expand_channel_weights(channel_gate))
    spatial_avg = mint.mean(channel_refined, dim=1, keepdim=True)
    spatial_max = mint.amax(channel_refined, dim=1, keepdim=True)
    spatial_cat = mint.cat((spatial_avg, spatial_max), dim=1)
    spatial_map = mint_nn.sigmoid(conv2d(spatial_cat, spatial_w, spatial_b, padding=1))
    refined = mint.mul(channel_refined, spatial_map)
    return mint.add(x, refined)

def workload(x, w, b, fc1, fc2, spatial_w, spatial_b):
    return cbam_block(x, w, b, fc1, fc2, spatial_w, spatial_b)

def run_normal(*inputs):
    return workload(*inputs)
