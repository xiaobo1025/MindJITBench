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

SCENARIO_NAME = "train_qwen3_layer"
SUPPORTED_MODES = ("train",)
MODEL_PATH = "/home/ma-user/work/models/Qwen3-0.6B-Base"
LAYER_IDX = 0
ATTN_IMPLEMENTATION = "flash_attention_2"
BATCH_SIZE = 1
SEQ_LEN = 4096
NP_DTYPE = np.float16

def _load_model_config():
    config_path = Path(MODEL_PATH) / "config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))

MODEL_CONFIG = _load_model_config()
HIDDEN_SIZE = int(MODEL_CONFIG["hidden_size"])
NUM_LAYERS = int(MODEL_CONFIG["num_hidden_layers"])
if not (0 <= LAYER_IDX < NUM_LAYERS):
    raise ValueError(f"LAYER_IDX={LAYER_IDX} out of range [0, {NUM_LAYERS - 1}]")

_MODEL_BUNDLE = None

def _get_model_bundle():
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        from mindone.transformers.models.qwen3 import Qwen3ForCausalLM

        print("Loading Qwen3-0.6B-Base ...")
        model = Qwen3ForCausalLM.from_pretrained(
            MODEL_PATH,
            attn_implementation=ATTN_IMPLEMENTATION,
            mindspore_dtype=ms.float16,
        )
        model.set_train()
        base = model.model
        if "paged" in base.config._attn_implementation:
            raise NotImplementedError("This benchmark supports non-paged attention only.")
        _MODEL_BUNDLE = {
            "model": model,
            "base": base,
            "decoder_layer": base.layers[LAYER_IDX],
            "rotary_emb": base.rotary_emb,
        }
    return _MODEL_BUNDLE

def build_shape_tag():
    return f"{BATCH_SIZE}x{SEQ_LEN}x{HIDDEN_SIZE}_layer{LAYER_IDX}_attn_bwd"

def make_inputs(seed=0):
    rng = np.random.default_rng(seed if seed else 42)
    inputs_embeds = Tensor((rng.standard_normal((BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE)) * 0.02).astype(NP_DTYPE))
    attention_mask = Tensor(np.ones((BATCH_SIZE, SEQ_LEN), dtype=np.bool_))
    return inputs_embeds, attention_mask

def loss_fn(inputs_embeds, attention_mask):
    from mindone.transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from mindone.transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

    del attention_mask
    bundle = _get_model_bundle()
    base = bundle["base"]
    decoder_layer = bundle["decoder_layer"]
    rotary_emb = bundle["rotary_emb"]
    cache_position = mint.arange(SEQ_LEN)
    position_ids = cache_position.unsqueeze(0)
    position_embeddings = rotary_emb(inputs_embeds, position_ids)
    attn = decoder_layer.self_attn
    hidden_states = inputs_embeds
    bsz, q_len, _ = hidden_states.shape
    head_dim = attn.head_dim
    hidden_shape = (bsz, q_len, -1, head_dim)
    query_states = attn.q_norm(attn.q_proj(hidden_states).view(hidden_shape)).swapaxes(1, 2)
    key_states = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).swapaxes(1, 2)
    value_states = attn.v_proj(hidden_states).view(hidden_shape).swapaxes(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    attention_interface = eager_attention_forward
    if base.config._attn_implementation != "eager":
        if base.config._attn_implementation != "sdpa":
            attention_interface = ALL_ATTENTION_FUNCTIONS[base.config._attn_implementation]

    attn_output, _ = attention_interface(
        attn,
        query_states,
        key_states,
        value_states,
        None,
        dropout=0.0 if not attn.training else attn.attention_dropout,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
    )
    hidden_states = attn_output.reshape(bsz, q_len, -1).contiguous()
    hidden_states = attn.o_proj(hidden_states)
    return mint.mean(hidden_states.astype(ms.float32))

_GRAD_FN = None

def _get_grad_fn():
    global _GRAD_FN
    if _GRAD_FN is None:
        attention = _get_model_bundle()["decoder_layer"].self_attn
        _GRAD_FN = ms.value_and_grad(
            loss_fn, grad_position=(0,), weights=attention.trainable_params()
        )
    return _GRAD_FN

def train_step(inputs_embeds, attention_mask):
    return _get_grad_fn()(inputs_embeds, attention_mask)

def workload(inputs_embeds, attention_mask):
    return train_step(inputs_embeds, attention_mask)

def run_normal(*inputs):
    return workload(*inputs)
