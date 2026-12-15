import math
import sys
from pathlib import Path

import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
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

SCENARIO_NAME = "train_transformer_block"
SUPPORTED_MODES = ("train",)
BATCH = 1
SEQ_LEN = 4096
HIDDEN = 1024
NUM_HEADS = 8
HEAD_DIM = HIDDEN // NUM_HEADS
FFN_RATIO = 4
NP_DTYPE = np.float16
SCALE = 1.0 / math.sqrt(HEAD_DIM)

def build_shape_tag():
    return f"{BATCH}x{SEQ_LEN}x{HIDDEN}_h{NUM_HEADS}_ffn{FFN_RATIO}_bwd"

def _rand(shape, rng, scale=0.02):
    return Tensor((rng.standard_normal(shape) * scale).astype(NP_DTYPE))

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = _rand((BATCH, SEQ_LEN, HIDDEN), rng)
    wq = _rand((HIDDEN, HIDDEN), rng)
    wk = _rand((HIDDEN, HIDDEN), rng)
    wv = _rand((HIDDEN, HIDDEN), rng)
    wo = _rand((HIDDEN, HIDDEN), rng)
    w1 = _rand((HIDDEN, HIDDEN * FFN_RATIO), rng)
    w2 = _rand((HIDDEN * FFN_RATIO, HIDDEN), rng)
    ln1_gamma = Tensor(np.ones(HIDDEN, dtype=NP_DTYPE))
    ln1_beta = Tensor(np.zeros(HIDDEN, dtype=NP_DTYPE))
    ln2_gamma = Tensor(np.ones(HIDDEN, dtype=NP_DTYPE))
    ln2_beta = Tensor(np.zeros(HIDDEN, dtype=NP_DTYPE))
    return x, wq, wk, wv, wo, w1, w2, ln1_gamma, ln1_beta, ln2_gamma, ln2_beta

def _layer_norm(x, gamma, beta, eps=1e-5):
    return mint_nn.layer_norm(x, (x.shape[-1],), weight=gamma, bias=beta, eps=eps)

def transformer_block(x, wq, wk, wv, wo, w1, w2, ln1_g, ln1_b, ln2_g, ln2_b):
    normed = _layer_norm(x, ln1_g, ln1_b)
    q = mint.matmul(normed, wq)
    k = mint.matmul(normed, wk)
    v = mint.matmul(normed, wv)
    attn_out = ms.ops.flash_attention_score(q, k, v, NUM_HEADS)
    o = mint.matmul(attn_out, wo)
    x = mint.add(x, o)

    normed = _layer_norm(x, ln2_g, ln2_b)
    h = mint.matmul(normed, w1)
    h = mint_nn.gelu(h)
    h = mint.matmul(h, w2)
    return mint.add(x, h)

def forward_workload(x, wq, wk, wv, wo, w1, w2, ln1_g, ln1_b, ln2_g, ln2_b):
    return transformer_block(x, wq, wk, wv, wo, w1, w2, ln1_g, ln1_b, ln2_g, ln2_b)

def loss_fn(x, wq, wk, wv, wo, w1, w2, ln1_g, ln1_b, ln2_g, ln2_b):
    out = forward_workload(x, wq, wk, wv, wo, w1, w2, ln1_g, ln1_b, ln2_g, ln2_b)
    return mint.mean(out.astype(ms.float32))

grad_fn = ms.value_and_grad(loss_fn, grad_position=tuple(range(11)))

def train_step(*args):
    return grad_fn(*args)

def workload(x, wq, wk, wv, wo, w1, w2, ln1_g, ln1_b, ln2_g, ln2_b):
    return train_step(x, wq, wk, wv, wo, w1, w2, ln1_g, ln1_b, ln2_g, ln2_b)

def run_normal(*inputs):
    return workload(*inputs)
