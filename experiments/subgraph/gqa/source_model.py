import argparse
import json
import sys
from pathlib import Path
import math
import numpy as np
import mindspore as ms
import mindspore.mint as mint
from mindspore import Tensor

SCENARIO_NAME = "gqa"
SUPPORTED_MODES = ("infer", "train")
TRAIN_GRAD_POSITIONS = (0, 1, 2, 3, 4)
BATCH = 4
SEQ_LEN = 128
HIDDEN = 256
NUM_QUERY_HEADS = 4
NUM_KV_GROUPS = 2
HEAD_DIM = HIDDEN // NUM_QUERY_HEADS
KV_HIDDEN = NUM_KV_GROUPS * HEAD_DIM
NP_DTYPE = np.float16
RTOL = 1e-2
ATOL = 1e-2

THIS_FILE = Path(__file__).resolve()
THIS_DIR = THIS_FILE.parent
EXAMPLES_DIR = THIS_FILE.parents[1]
BENCHMARKS_DIR = THIS_FILE.parents[2]
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

SCALE = 1.0 / math.sqrt(HEAD_DIM)

def build_shape_tag():
    return f"{BATCH}x{SEQ_LEN}x{HIDDEN}_qh{NUM_QUERY_HEADS}_kvg{NUM_KV_GROUPS}"

def _randn(shape, rng, scale=0.02):
    return Tensor((rng.standard_normal(shape) * scale).astype(NP_DTYPE))

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    x = _randn((BATCH, SEQ_LEN, HIDDEN), rng)
    wq = _randn((HIDDEN, HIDDEN), rng)
    wk = _randn((HIDDEN, KV_HIDDEN), rng)
    wv = _randn((HIDDEN, KV_HIDDEN), rng)
    wo = _randn((HIDDEN, HIDDEN), rng)
    return x, wq, wk, wv, wo

def _scaled_attention(q, k, v):
    scores = mint.matmul(q, mint.transpose(k, 1, 2))
    scores = mint.mul(scores, 1.0 / float(np.sqrt(HEAD_DIM)))
    probs = mint.softmax(scores, dim=-1)
    return mint.matmul(probs, v)

#[!Attention] 这里我添加了transformer block 相同的注意力部分，这样会不会好一点嗯

def gqa_block(x, wq, wk, wv, wo):
    q = mint.matmul(x, wq)
    k = mint.matmul(x, wk)
    v = mint.matmul(x, wv)
    q_heads = mint.chunk(q, NUM_QUERY_HEADS, dim=-1)
    k_groups = mint.chunk(k, NUM_KV_GROUPS, dim=-1)
    v_groups = mint.chunk(v, NUM_KV_GROUPS, dim=-1)
    heads_per_group = NUM_QUERY_HEADS // NUM_KV_GROUPS
    outputs = []
    for group_index, (k_group, v_group) in enumerate(zip(k_groups, v_groups)):
        begin = group_index * heads_per_group
        end = begin + heads_per_group
        for q_head in q_heads[begin:end]:
            outputs.append(_scaled_attention(q_head, k_group, v_group))
    merged = mint.cat(tuple(outputs), dim=-1)
    projected = mint.matmul(merged, wo)
    return mint.add(x, projected)

def workload(x, wq, wk, wv, wo):
    return gqa_block(x, wq, wk, wv, wo)

def run_normal(*inputs):
    return workload(*inputs)
