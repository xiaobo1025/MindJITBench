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

SCENARIO_NAME = "embedding_mixer"
SUPPORTED_MODES = ("infer", "train")
# token/position/segment/domain ids (0-3) are integer lookup indices.
TRAIN_GRAD_POSITIONS = (4, 5, 6, 7, 8, 9, 10, 11)
BATCH = 4
SEQ_LEN = 128
HIDDEN = 256
NP_DTYPE = np.float16

def build_shape_tag():
    return f"{BATCH}x{SEQ_LEN}x{HIDDEN}_embmix"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    token_ids = int_tensor((BATCH, SEQ_LEN), 2048, rng)
    pos_ids = int_tensor((BATCH, SEQ_LEN), 256, rng)
    seg_ids = int_tensor((BATCH, SEQ_LEN), 4, rng)
    domain_ids = int_tensor((BATCH, SEQ_LEN), 16, rng)
    token_table = randn_tensor((2048, 128), rng, dtype=NP_DTYPE)
    pos_table = randn_tensor((256, 64), rng, dtype=NP_DTYPE)
    seg_table = randn_tensor((4, 32), rng, dtype=NP_DTYPE)
    domain_table = randn_tensor((16, 32), rng, dtype=NP_DTYPE)
    token_proj = randn_tensor((128, HIDDEN), rng, dtype=NP_DTYPE)
    pos_proj = randn_tensor((64, HIDDEN), rng, dtype=NP_DTYPE)
    seg_proj = randn_tensor((32, HIDDEN), rng, dtype=NP_DTYPE)
    domain_proj = randn_tensor((32, HIDDEN), rng, dtype=NP_DTYPE)
    return token_ids, pos_ids, seg_ids, domain_ids, token_table, pos_table, seg_table, domain_table, token_proj, pos_proj, seg_proj, domain_proj

def embedding_mixer_block(token_ids, pos_ids, seg_ids, domain_ids, token_table, pos_table, seg_table, domain_table,
                          token_proj, pos_proj, seg_proj, domain_proj):
    token_embed = linear(mint_nn.embedding(token_ids, token_table), token_proj)
    pos_embed = linear(mint_nn.embedding(pos_ids, pos_table), pos_proj)
    seg_embed = linear(mint_nn.embedding(seg_ids, seg_table), seg_proj)
    domain_embed = linear(mint_nn.embedding(domain_ids, domain_table), domain_proj)
    return mint.add(mint.add(token_embed, pos_embed), mint.add(seg_embed, domain_embed))

def workload(token_ids, pos_ids, seg_ids, domain_ids, token_table, pos_table, seg_table, domain_table, token_proj,
             pos_proj, seg_proj, domain_proj):
    return embedding_mixer_block(
        token_ids, pos_ids, seg_ids, domain_ids, token_table, pos_table, seg_table, domain_table,
        token_proj, pos_proj, seg_proj, domain_proj,
    )

def run_normal(*inputs):
    return workload(*inputs)
