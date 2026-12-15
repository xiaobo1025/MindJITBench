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

SCENARIO_NAME = "moe_routed"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4)
HIDDEN = 256
EXPERT_BUCKETS = (48, 24, 16, 8)
EXPERT_INTERMEDIATES = (512, 384, 640, 256)
NP_DTYPE = np.float16

def build_shape_tag():
    buckets = "-".join(str(value) for value in EXPERT_BUCKETS)
    widths = "-".join(str(value) for value in EXPERT_INTERMEDIATES)
    return f"tok{buckets}_h{HIDDEN}_exp{widths}"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    expert_tokens = tuple(randn_tensor((token_count, HIDDEN), rng, dtype=NP_DTYPE) for token_count in EXPERT_BUCKETS)
    w_gates = tuple(randn_tensor((HIDDEN, hidden), rng, dtype=NP_DTYPE) for hidden in EXPERT_INTERMEDIATES)
    w_ups = tuple(randn_tensor((HIDDEN, hidden), rng, dtype=NP_DTYPE) for hidden in EXPERT_INTERMEDIATES)
    w_downs = tuple(randn_tensor((hidden, HIDDEN), rng, dtype=NP_DTYPE) for hidden in EXPERT_INTERMEDIATES)
    merge_proj = randn_tensor((HIDDEN, HIDDEN), rng, dtype=NP_DTYPE)
    return expert_tokens, w_gates, w_ups, w_downs, merge_proj

def moe_expert_branch(tokens, w_gate, w_up, w_down):
    gate_proj = linear(tokens, w_gate)
    up = linear(tokens, w_up)
    gate = mint_nn.silu(gate_proj)
    fused = mint.mul(gate, up)
    return linear(fused, w_down)

def moe_block(expert_tokens, w_gates, w_ups, w_downs, merge_proj):
    outputs = []
    for tokens, w_gate, w_up, w_down in zip(expert_tokens, w_gates, w_ups, w_downs):
        outputs.append(moe_expert_branch(tokens, w_gate, w_up, w_down))
    merged = mint.cat(tuple(outputs), dim=0)
    return linear(merged, merge_proj)

def workload(expert_tokens, w_gates, w_ups, w_downs, merge_proj):
    return moe_block(expert_tokens, w_gates, w_ups, w_downs, merge_proj)

def run_normal(*inputs):
    return workload(*inputs)
