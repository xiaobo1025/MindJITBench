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

SCENARIO_NAME = "falcon_block"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
BATCH = 4
SEQ_LEN = 128
HIDDEN = 256
NUM_HEADS = 4
HEAD_DIM = HIDDEN // NUM_HEADS
INTERMEDIATE = 640
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH}x{SEQ_LEN}x{HIDDEN}_h{NUM_HEADS}_ffn{INTERMEDIATE}"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = randn_tensor((BATCH, SEQ_LEN, HIDDEN), rng, dtype=NP_DTYPE)
    gamma = ms.Tensor(np.ones((HIDDEN,), dtype=NP_DTYPE))
    beta = ms.Tensor(np.zeros((HIDDEN,), dtype=NP_DTYPE))
    wq = randn_tensor((HIDDEN, HIDDEN), rng, dtype=NP_DTYPE)
    wk = randn_tensor((HIDDEN, HEAD_DIM), rng, dtype=NP_DTYPE)
    wv = randn_tensor((HIDDEN, HEAD_DIM), rng, dtype=NP_DTYPE)
    wo = randn_tensor((HIDDEN, HIDDEN), rng, dtype=NP_DTYPE)
    w_gate = randn_tensor((HIDDEN, INTERMEDIATE), rng, dtype=NP_DTYPE)
    w_up = randn_tensor((HIDDEN, INTERMEDIATE), rng, dtype=NP_DTYPE)
    w_down = randn_tensor((INTERMEDIATE, HIDDEN), rng, dtype=NP_DTYPE)
    return x, gamma, beta, wq, wk, wv, wo, w_gate, w_up, w_down

def scaled_attention(q, k, v):
    scores = mint.matmul(q, mint.transpose(k, 1, 2))
    scores = mint.mul(scores, 1.0 / float(np.sqrt(HEAD_DIM)))
    probs = mint.softmax(scores, dim=-1)
    return mint.matmul(probs, v)

def mqa_branch(x, wq, wk, wv, wo):
    q = linear(x, wq)
    k = linear(x, wk)
    v = linear(x, wv)
    outputs = []
    for q_head in mint.chunk(q, NUM_HEADS, dim=-1):
        outputs.append(scaled_attention(q_head, k, v))
    merged = mint.cat(tuple(outputs), dim=-1)
    return linear(merged, wo)

def swiglu_branch(x, w_gate, w_up, w_down):
    gate_proj = linear(x, w_gate)
    up = linear(x, w_up)
    gate = mint_nn.silu(gate_proj)
    fused = mint.mul(gate, up)
    return linear(fused, w_down)

def falcon_block(x, gamma, beta, wq, wk, wv, wo, w_gate, w_up, w_down):
    normed = layer_norm(x, gamma, beta)
    attn = mqa_branch(normed, wq, wk, wv, wo)
    ffn = swiglu_branch(normed, w_gate, w_up, w_down)
    return mint.add(x, mint.add(attn, ffn))

def workload(x, gamma, beta, wq, wk, wv, wo, w_gate, w_up, w_down):
    return falcon_block(x, gamma, beta, wq, wk, wv, wo, w_gate, w_up, w_down)

def run_normal(*inputs):
    return workload(*inputs)
