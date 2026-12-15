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

SCENARIO_NAME = "fanout_branch_fusion"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4, 5, 6, 7, 8)
BATCH = 4
SEQ_LEN = 128
HIDDEN = 256
BRANCH_WIDTHS = (512, 768, 384, 256)
NP_DTYPE = np.float16

def build_shape_tag():
    widths = "-".join(str(value) for value in BRANCH_WIDTHS)
    return f"{BATCH}x{SEQ_LEN}x{HIDDEN}_br{widths}"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = randn_tensor((BATCH, SEQ_LEN, HIDDEN), rng, dtype=NP_DTYPE)
    wa = randn_tensor((HIDDEN, 512), rng, dtype=NP_DTYPE)
    wb = randn_tensor((HIDDEN, 768), rng, dtype=NP_DTYPE)
    wc = randn_tensor((HIDDEN, 384), rng, dtype=NP_DTYPE)
    wd = randn_tensor((HIDDEN, 256), rng, dtype=NP_DTYPE)
    wa2 = randn_tensor((512, HIDDEN), rng, dtype=NP_DTYPE)
    wb2 = randn_tensor((768, HIDDEN), rng, dtype=NP_DTYPE)
    wc2 = randn_tensor((384, HIDDEN), rng, dtype=NP_DTYPE)
    wd2 = randn_tensor((256, HIDDEN), rng, dtype=NP_DTYPE)
    return x, wa, wb, wc, wd, wa2, wb2, wc2, wd2

def fanout_block(x, wa, wb, wc, wd, wa2, wb2, wc2, wd2):
    proj_a = linear(x, wa)
    proj_b = linear(x, wb)
    proj_c = linear(x, wc)
    proj_d = linear(x, wd)

    branch_a = linear(mint_nn.relu(proj_a), wa2)
    branch_b = linear(mint_nn.gelu(proj_b), wb2)
    branch_c = linear(mint_nn.silu(proj_c), wc2)
    branch_d = linear(mint_nn.relu(proj_d), wd2)

    pair_ab = mint.add(branch_a, branch_b)
    pair_cd = mint.add(branch_c, branch_d)
    fused = mint.add(pair_ab, pair_cd)
    return mint.add(x, fused)

def workload(x, wa, wb, wc, wd, wa2, wb2, wc2, wd2):
    return fanout_block(x, wa, wb, wc, wd, wa2, wb2, wc2, wd2)

def run_normal(*inputs):
    return workload(*inputs)
