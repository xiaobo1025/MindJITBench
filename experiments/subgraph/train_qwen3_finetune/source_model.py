import sys
from pathlib import Path
import json

import mindspore as ms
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

SCENARIO_NAME = "train_qwen3_finetune"
SUPPORTED_MODES = ("train",)
MODEL_PATH = "/home/ma-user/work/models/Qwen3-0.6B-Base"
BATCH_SIZE = 1
SEQ_LEN = 256
NP_DTYPE = np.float16

def _load_model_config():
    config_path = Path(MODEL_PATH) / "config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))

MODEL_CONFIG = _load_model_config()
HIDDEN_SIZE = int(MODEL_CONFIG["hidden_size"])
VOCAB_SIZE = int(MODEL_CONFIG["vocab_size"])

_MODEL = None

def _get_model():
    global _MODEL
    if _MODEL is None:
        from mindone.transformers.models.qwen3 import Qwen3ForCausalLM

        print("Loading Qwen3-0.6B-Base ...")
        _MODEL = Qwen3ForCausalLM.from_pretrained(
            MODEL_PATH,
            attn_implementation="flash_attention_2",
            mindspore_dtype=ms.float16,
        )
        _MODEL.set_train()
    return _MODEL

def build_shape_tag():
    return f"{BATCH_SIZE}x{SEQ_LEN}x{HIDDEN_SIZE}_ft_bwd"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed if seed else 42)
    inputs_embeds = Tensor((rng.standard_normal((BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE)) * 0.02).astype(NP_DTYPE))
    attention_mask = Tensor(np.ones((BATCH_SIZE, SEQ_LEN), dtype=np.bool_))
    labels_np = rng.integers(0, VOCAB_SIZE, size=(BATCH_SIZE, SEQ_LEN), dtype=np.int32)
    labels = Tensor(labels_np, ms.int32)
    return inputs_embeds, attention_mask, labels

def loss_fn(inputs_embeds, attention_mask, labels):
    model = _get_model()
    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
    )
    return outputs[0]

_GRAD_FN = None

def _get_grad_fn():
    global _GRAD_FN
    if _GRAD_FN is None:
        model = _get_model()
        _GRAD_FN = ms.value_and_grad(
            loss_fn, grad_position=(0,), weights=model.trainable_params()
        )
    return _GRAD_FN

def train_step(inputs_embeds, attention_mask, labels):
    return _get_grad_fn()(inputs_embeds, attention_mask, labels)

def workload(inputs_embeds, attention_mask, labels):
    return train_step(inputs_embeds, attention_mask, labels)

def run_normal(*inputs):
    return workload(*inputs)
