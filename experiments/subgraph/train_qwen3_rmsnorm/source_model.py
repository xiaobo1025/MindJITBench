import sys
from pathlib import Path
import json

import mindspore as ms
import mindspore.mint as mint
import numpy as np
from mindspore import Tensor

THIS_FILE = Path(__file__).resolve()
THIS_DIR = THIS_FILE.parent
EXAMPLES_DIR = THIS_FILE.parents[1]
BENCHMARKS_DIR = THIS_FILE.parents[2]
MINDONE_DIR = Path("/home/ma-user/work/mindone")
for path in (str(MINDONE_DIR), str(EXAMPLES_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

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

SCENARIO_NAME = "train_qwen3_rmsnorm"
SUPPORTED_MODES = ("train",)
MODEL_PATH = "/home/ma-user/work/models/Qwen3-0.6B-Base"
LAYER_IDX = 0
BATCH_SIZE = 1
SEQ_LEN = 4096
NP_DTYPE = np.float16

def _load_model_config():
    config_path = Path(MODEL_PATH) / "config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))

MODEL_CONFIG = _load_model_config()
HIDDEN_SIZE = int(MODEL_CONFIG["hidden_size"])
RMS_NORM_EPS = float(MODEL_CONFIG["rms_norm_eps"])
NUM_LAYERS = int(MODEL_CONFIG["num_hidden_layers"])
if not (0 <= LAYER_IDX < NUM_LAYERS):
    raise ValueError(f"LAYER_IDX={LAYER_IDX} out of range [0, {NUM_LAYERS - 1}]")

def build_shape_tag():
    return f"{BATCH_SIZE}x{SEQ_LEN}x{HIDDEN_SIZE}_layer{LAYER_IDX}_rmsnorm_bwd"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed if seed else 42)
    inputs_embeds = Tensor((rng.standard_normal((BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE)) * 0.02).astype(NP_DTYPE))
    weight = Tensor(np.ones((HIDDEN_SIZE,), dtype=NP_DTYPE))
    return inputs_embeds, weight

def loss_fn(inputs_embeds, weight):
    x = inputs_embeds.to(ms.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * mint.rsqrt(variance + RMS_NORM_EPS)
    x = x.astype(inputs_embeds.dtype) * weight
    return mint.mean(x.astype(ms.float32))

grad_fn = ms.value_and_grad(loss_fn, grad_position=(0, 1))

def train_step(inputs_embeds, weight):
    return grad_fn(inputs_embeds, weight)

def workload(inputs_embeds, weight):
    return train_step(inputs_embeds, weight)

def run_normal(*inputs):
    return workload(*inputs)
