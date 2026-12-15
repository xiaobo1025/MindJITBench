import argparse
import json
import sys
from pathlib import Path

import numpy as np
import mindspore as ms
import mindspore.mint as mint
from mindspore import Tensor

SCENARIO_NAME = "mqa"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4)
BATCH = 4
SEQ_LEN = 128
HIDDEN = 256
NUM_HEADS = 4
HEAD_DIM = HIDDEN // NUM_HEADS
NP_DTYPE = np.float16
RTOL = 1e-2
ATOL = 1e-2

THIS_FILE = Path(__file__).resolve()
THIS_DIR = THIS_FILE.parent
EXAMPLES_DIR = THIS_FILE.parents[1]
BENCHMARKS_DIR = THIS_FILE.parents[2]
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

def build_shape_tag():
    return f"{BATCH}x{SEQ_LEN}x{HIDDEN}_h{NUM_HEADS}"

def _randn(shape, rng, scale=0.02):
    return Tensor((rng.standard_normal(shape) * scale).astype(NP_DTYPE))

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = _randn((BATCH, SEQ_LEN, HIDDEN), rng)
    wq = _randn((HIDDEN, HIDDEN), rng)
    wk = _randn((HIDDEN, HEAD_DIM), rng)
    wv = _randn((HIDDEN, HEAD_DIM), rng)
    wo = _randn((HIDDEN, HIDDEN), rng)
    return x, wq, wk, wv, wo

def _scaled_attention(q, k, v):
    scores = mint.matmul(q, mint.transpose(k, 1, 2))
    scores = mint.mul(scores, 1.0 / float(np.sqrt(HEAD_DIM)))
    probs = mint.softmax(scores, dim=-1)
    return mint.matmul(probs, v)

def mqa_block(x, wq, wk, wv, wo):
    q = mint.matmul(x, wq)
    k = mint.matmul(x, wk)
    v = mint.matmul(x, wv)
    outputs = []
    for q_head in mint.chunk(q, NUM_HEADS, dim=-1):
        outputs.append(_scaled_attention(q_head, k, v))
    merged = mint.cat(tuple(outputs), dim=-1)
    projected = mint.matmul(merged, wo)
    return mint.add(x, projected)

def workload(x, wq, wk, wv, wo):
    return mqa_block(x, wq, wk, wv, wo)

def run_normal(*inputs):
    return workload(*inputs)
