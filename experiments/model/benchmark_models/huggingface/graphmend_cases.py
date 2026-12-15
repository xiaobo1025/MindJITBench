"""GraphMend Table 2 中三个完整 HuggingFace forward workload。

模型主体复用 MindOne 对 HuggingFace Transformers 的 MindSpore 移植。这里只负责
固化官方配置和推理输入；不下载权重，也不包含 loss、训练或反向路径。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import mindspore as ms
from mindspore import Tensor, nn, ops

from common.torchbench_port.common import BenchmarkCase


_MINDONE_ROOT = Path("/home/ma-user/work/mindone")
if str(_MINDONE_ROOT) not in sys.path:
    sys.path.insert(0, str(_MINDONE_ROOT))

from transformers import BioGptConfig, Phi3Config  # noqa: E402
from mindone.transformers.models.biogpt.modeling_biogpt import BioGptForCausalLM  # noqa: E402
from mindone.transformers.models.phi3 import modeling_phi3 as phi3_modeling  # noqa: E402
from mindone.transformers.models.phi3.modeling_phi3 import (  # noqa: E402
    Phi3ForCausalLM, Phi3LongRoPEScaledRotaryEmbedding, rotate_half,
)


class BioGptForwardWithOriginalDC(nn.Cell):
    """BioGPT forward，并保留 Transformers 4.52.4 causal-mask DC guard。"""

    def __init__(self, config):
        super().__init__()
        self.model = BioGptForCausalLM(config)

    def construct(self, input_ids, attention_mask):
        # 来源：transformers v4.52.4 BioGptModel._update_causal_mask。
        # 这是原始 Python 数据依赖条件，当前阶段不得改写为 ops.where/ops.cond。
        if attention_mask is not None and (attention_mask == 0.0).any():
            effective_attention_mask = attention_mask
        else:
            effective_attention_mask = None
        return self.model(
            input_ids=input_ids,
            attention_mask=effective_attention_mask,
            use_cache=False,
            return_dict=False,
        )[0]


class _ForwardOnlyCase(BenchmarkCase):
    default_mode = "infer"
    default_batch_size = 1

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        if self.mode != "infer":
            raise ValueError(f"{self.name} 仅迁移 forward，请使用 mode='infer'")

    def train_step(self):
        raise NotImplementedError(f"{self.name} 仅用于 forward 整图捕获")


class BioGptBenchmark(_ForwardOnlyCase):
    name = "biogpt"
    seq_len = 512

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        config = BioGptConfig(
            vocab_size=42384,
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            max_position_embeddings=1024,
            layerdrop=0.0,
            use_cache=False,
        )
        self.model = BioGptForwardWithOriginalDC(config)
        rng = np.random.default_rng(31)
        ids = rng.integers(3, config.vocab_size, (self.batch_size, self.seq_len), dtype=np.int32)
        mask = np.ones((self.batch_size, self.seq_len), dtype=np.int32)
        mask[:, -1] = 0
        ids[:, -1] = config.pad_token_id
        self.input_ids = Tensor(ids, ms.int32)
        self.attention_mask = Tensor(mask, ms.int32)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.input_ids, self.attention_mask)



def _phi4_mini_config():
    # microsoft/Phi-4-mini-instruct 官方 config.json；其 architecture 是 Phi3ForCausalLM。
    long_factor = [
        1, 1.118320672, 1.250641126, 1.398617824, 1.564103225, 1.74916897,
        1.956131817, 2.187582649, 2.446418898, 2.735880826, 3.059592084,
        3.421605075, 3.826451687, 4.279200023, 4.785517845, 5.351743,
        5.984965424, 6.693110555, 7.485043894, 8.370679318, 9.36110372,
        10.4687158, 11.70738129, 13.09260651, 14.64173252, 16.37415215,
        18.31155283, 20.47818807, 22.90118105, 25.61086418, 28.64115884,
        32.03, 32.1, 32.13, 32.23, 32.6, 32.61, 32.64, 32.66, 32.7,
        32.71, 32.93, 32.97, 33.28, 33.49, 33.5, 44.16, 47.77,
    ]
    return Phi3Config(
        vocab_size=200064, hidden_size=3072, intermediate_size=8192,
        num_hidden_layers=32, num_attention_heads=24, num_key_value_heads=8,
        max_position_embeddings=131072, original_max_position_embeddings=4096,
        rope_theta=10000.0, partial_rotary_factor=0.75,
        rope_scaling={"type": "longrope", "short_factor": [1.0] * 48, "long_factor": long_factor},
        sliding_window=262144, attention_dropout=0.0, resid_pdrop=0.0,
        embd_pdrop=0.0, hidden_act="silu", rms_norm_eps=1e-5,
        bos_token_id=199999, eos_token_id=199999, pad_token_id=199999,
        tie_word_embeddings=True, use_cache=False,
    )


class Phi4LongRoPEWithOriginalDC(Phi3LongRoPEScaledRotaryEmbedding):
    """补齐 MindOne 漏存的配置字段；继承的 construct 原样保留 forward DC。"""

    def __init__(self, config):
        super().__init__(config)
        self.dim = int(config.hidden_size / config.num_attention_heads * config.partial_rotary_factor)
        self.base = config.rope_theta
        self.max_position_embeddings = config.max_position_embeddings


def apply_phi4_partial_rotary(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """按官方 partial_rotary_factor 只旋转 Q/K 前 rotary_dim 维。"""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_rot = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return ops.cat((q_rot, q_pass), axis=-1), ops.cat((k_rot, k_pass), axis=-1)


class Phi4MiniInstructBenchmark(_ForwardOnlyCase):
    name = "Phi-4-mini-instruct"
    seq_len = 512

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        config = _phi4_mini_config()
        # MindOne 旧 Phi3 实现未处理 Phi-4 的 partial_rotary_factor。只修复
        # Q/K 维度适配，不改 long-RoPE 中的数据依赖 if/else。
        phi3_modeling.apply_rotary_pos_emb = apply_phi4_partial_rotary
        self.model = Phi3ForCausalLM(config)
        for layer in self.model.model.layers:
            layer.self_attn.rotary_emb = Phi4LongRoPEWithOriginalDC(config)
        rng = np.random.default_rng(37)
        ids = rng.integers(0, config.vocab_size - 1, (self.batch_size, self.seq_len), dtype=np.int32)
        self.input_ids = Tensor(ids, ms.int32)
        self.attention_mask = ops.ones(self.input_ids.shape, ms.int32)
        self.position_ids = Tensor(
            np.tile(np.arange(self.seq_len, dtype=np.int32), (self.batch_size, 1)), ms.int32
        )

    def infer_step(self):
        self.model.set_train(False)
        return self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            position_ids=self.position_ids,
            use_cache=False,
            return_dict=False,
        )[0]
