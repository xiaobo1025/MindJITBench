"""完整 T5/BART encoder-decoder 的纯 MindSpore 前向实现。"""
from __future__ import annotations

import logging
import math
import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.ops as ops
from mindspore import Parameter, Tensor, nn


logger = logging.getLogger(__name__)


class TiedHead(nn.Cell):
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def construct(self, x):
        # 官方 tied LM head 与 hidden states 使用相同计算 dtype。MindSpore
        # to_float flag 不会改写这里跨 Cell 直接读取的裸 Parameter，因此显式对齐。
        weight = self.embedding.embedding_table
        # 不同捕获前端对 to_float flag 的边界 cast 时机不同；以 tied
        # Parameter 的真实 dtype 为准，保证两侧类型一致。
        x = x.astype(weight.dtype)
        return mint.matmul(x, weight.transpose((1, 0)))


class RMSNorm(nn.Cell):
    def __init__(self, hidden, eps=1e-6):
        super().__init__()
        self.weight = Parameter(Tensor(np.ones((hidden,), np.float32)), name="weight")
        self.eps = eps

    def construct(self, x):
        variance = mint.mean(x * x, dim=-1, keepdim=True)
        return x * mint.rsqrt(variance + self.eps) * self.weight


def _relative_buckets(length, buckets=32, max_distance=128, bidirectional=True):
    context = np.arange(length)[:, None]
    memory = np.arange(length)[None, :]
    relative = memory - context
    result = np.zeros_like(relative)
    if bidirectional:
        half = buckets // 2
        result += (relative > 0).astype(np.int32) * half
        relative = np.abs(relative)
        buckets = half
    else:
        relative = -np.minimum(relative, 0)
    exact = buckets // 2
    large = exact + (
        np.log(np.maximum(relative, 1) / exact) /
        math.log(max_distance / exact) * (buckets - exact)
    ).astype(np.int32)
    large = np.minimum(large, buckets - 1)
    result += np.where(relative < exact, relative, large)
    return result.astype(np.int32)


class T5Attention(nn.Cell):
    def __init__(self, hidden, heads, d_kv):
        super().__init__()
        inner = heads * d_kv
        self.heads, self.d_kv, self.inner = heads, d_kv, inner
        self.q = mint.nn.Linear(hidden, inner, bias=False)
        self.k = mint.nn.Linear(hidden, inner, bias=False)
        self.v = mint.nn.Linear(hidden, inner, bias=False)
        self.o = mint.nn.Linear(inner, hidden, bias=False)
        self.softmax = nn.Softmax(axis=-1)

    def _shape(self, x):
        b, n, _ = x.shape
        return x.reshape((b, n, self.heads, self.d_kv)).transpose((0, 2, 1, 3))

    def construct(self, query, key_value, position_bias):
        q, k, v = self._shape(self.q(query)), self._shape(self.k(key_value)), self._shape(self.v(key_value))
        b, _, qn, _ = q.shape
        kn = k.shape[2]
        scores = mint.bmm(q.reshape((-1, qn, self.d_kv)), k.reshape((-1, kn, self.d_kv)).transpose((0, 2, 1)))
        scores = scores.reshape((b, self.heads, qn, kn)) + position_bias
        probs = self.softmax(scores).reshape((-1, qn, kn))
        out = mint.bmm(probs, v.reshape((-1, kn, self.d_kv)))
        out = out.reshape((b, self.heads, qn, self.d_kv)).transpose((0, 2, 1, 3))
        return self.o(out.reshape((b, qn, self.inner)))


class T5FF(nn.Cell):
    def __init__(self, hidden, ff_hidden):
        super().__init__()
        self.wi = mint.nn.Linear(hidden, ff_hidden, bias=False)
        self.wo = mint.nn.Linear(ff_hidden, hidden, bias=False)
        self.relu = nn.ReLU()

    def construct(self, x):
        return self.wo(self.relu(self.wi(x)))


class T5EncoderBlock(nn.Cell):
    def __init__(self, hidden, heads, d_kv, ff_hidden):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(hidden), RMSNorm(hidden)
        self.attn = T5Attention(hidden, heads, d_kv)
        self.ff = T5FF(hidden, ff_hidden)

    def construct(self, x, bias):
        x = x + self.attn(self.norm1(x), self.norm1(x), bias)
        return x + self.ff(self.norm2(x))


class T5DecoderBlock(nn.Cell):
    def __init__(self, hidden, heads, d_kv, ff_hidden):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = RMSNorm(hidden), RMSNorm(hidden), RMSNorm(hidden)
        self.self_attn = T5Attention(hidden, heads, d_kv)
        self.cross_attn = T5Attention(hidden, heads, d_kv)
        self.ff = T5FF(hidden, ff_hidden)

    def construct(self, x, memory, self_bias, cross_bias):
        n = self.norm1(x)
        x = x + self.self_attn(n, n, self_bias)
        x = x + self.cross_attn(self.norm2(x), memory, cross_bias)
        return x + self.ff(self.norm3(x))


class T5ForConditionalGeneration(nn.Cell):
    def __init__(self, vocab, seq_len, hidden, ff_hidden, layers, heads, d_kv=64):
        super().__init__()
        self.shared = nn.Embedding(vocab, hidden)
        self.encoder = nn.CellList([T5EncoderBlock(hidden, heads, d_kv, ff_hidden) for _ in range(layers)])
        self.decoder = nn.CellList([T5DecoderBlock(hidden, heads, d_kv, ff_hidden) for _ in range(layers)])
        self.encoder_norm, self.decoder_norm = RMSNorm(hidden), RMSNorm(hidden)
        self.encoder_bias = nn.Embedding(32, heads)
        self.decoder_bias = nn.Embedding(32, heads)
        self.encoder_buckets = Tensor(_relative_buckets(seq_len, bidirectional=True), ms.int32)
        self.decoder_buckets = Tensor(_relative_buckets(seq_len, bidirectional=False), ms.int32)
        causal = np.triu(np.full((seq_len, seq_len), -1e4, np.float32), 1)
        self.causal = Tensor(causal[None, None, :, :], ms.float32)
        self.cross_zero = Tensor(np.zeros((1, heads, seq_len, seq_len), np.float32))
        self.head = TiedHead(self.shared)
        self.scale = hidden ** -0.5

    def _bias(self, embedding, buckets):
        return embedding(buckets).transpose((2, 0, 1))[None, :, :, :]

    def construct(self, input_ids, decoder_input_ids):
        # GraphMend Table 2（Transformers 4.52.4）中的 T5 workload
        # 包含 3 个 logger-call graph break。这里保留原始 HuggingFace
        # forward 路径中的 LC 形态；这些调用只产生日志，不改变 Tensor 结果。
        logger.warning(
            "`use_cache=True` is incompatible with gradient checkpointing. "
            "Setting `use_cache=False`..."
        )
        logger.warning(
            "Passing a tuple of `past_key_values` is deprecated; pass an "
            "`EncoderDecoderCache` instance instead."
        )
        logger.warning("You might want to consider setting `use_cache=True` to speed up decoding")

        enc = self.shared(input_ids)
        enc_bias = self._bias(self.encoder_bias, self.encoder_buckets)
        for block in self.encoder:
            enc = block(enc, enc_bias)
        enc = self.encoder_norm(enc)
        dec = self.shared(decoder_input_ids)
        dec_bias = self._bias(self.decoder_bias, self.decoder_buckets) + self.causal
        for block in self.decoder:
            dec = block(dec, enc, dec_bias, self.cross_zero)
        return self.head(self.decoder_norm(dec) * self.scale)


class BartAttention(nn.Cell):
    def __init__(self, hidden, heads):
        super().__init__()
        self.hidden, self.heads, self.dim = hidden, heads, hidden // heads
        self.q = mint.nn.Linear(hidden, hidden)
        self.k = mint.nn.Linear(hidden, hidden)
        self.v = mint.nn.Linear(hidden, hidden)
        self.o = mint.nn.Linear(hidden, hidden)
        self.softmax = nn.Softmax(axis=-1)

    def _shape(self, x):
        b, n, _ = x.shape
        return x.reshape((b, n, self.heads, self.dim)).transpose((0, 2, 1, 3))

    def construct(self, query, key_value, bias):
        q, k, v = self._shape(self.q(query)), self._shape(self.k(key_value)), self._shape(self.v(key_value))
        b, _, qn, _ = q.shape
        kn = k.shape[2]
        q = q * (self.dim ** -0.5)
        score = mint.bmm(q.reshape((-1, qn, self.dim)), k.reshape((-1, kn, self.dim)).transpose((0, 2, 1)))
        score = score.reshape((b, self.heads, qn, kn)) + bias
        prob = self.softmax(score).reshape((-1, qn, kn))
        out = mint.bmm(prob, v.reshape((-1, kn, self.dim)))
        out = out.reshape((b, self.heads, qn, self.dim)).transpose((0, 2, 1, 3)).reshape((b, qn, self.hidden))
        return self.o(out)


class BartEncoderBlock(nn.Cell):
    def __init__(self, hidden, heads, ff_hidden):
        super().__init__()
        self.attn = BartAttention(hidden, heads)
        self.norm1, self.norm2 = nn.LayerNorm((hidden,)), nn.LayerNorm((hidden,))
        self.fc1, self.fc2 = mint.nn.Linear(hidden, ff_hidden), mint.nn.Linear(ff_hidden, hidden)
        self.gelu = nn.GELU()

    def construct(self, x, zero_bias):
        x = self.norm1(x + self.attn(x, x, zero_bias))
        x = self.norm2(x + self.fc2(self.gelu(self.fc1(x))))

        # HuggingFace Transformers 4.52.4 BartEncoderLayer.forward 中的
        # FP16 overflow guard。Tensor 内容决定 Python if 分支，是
        # GraphMend Table 2 将 BART 标为 DC 的原始 pattern。
        if x.dtype == ms.float16 and (ops.isinf(x).any() or ops.isnan(x).any()):
            clamp_value = np.finfo(np.float16).max - 1000
            x = ops.clamp(x, min=-clamp_value, max=clamp_value)
        return x


class BartDecoderBlock(nn.Cell):
    def __init__(self, hidden, heads, ff_hidden):
        super().__init__()
        self.self_attn, self.cross_attn = BartAttention(hidden, heads), BartAttention(hidden, heads)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm((hidden,)), nn.LayerNorm((hidden,)), nn.LayerNorm((hidden,))
        self.fc1, self.fc2 = mint.nn.Linear(hidden, ff_hidden), mint.nn.Linear(ff_hidden, hidden)
        self.gelu = nn.GELU()

    def construct(self, x, memory, causal, zero_bias):
        x = self.norm1(x + self.self_attn(x, x, causal))
        x = self.norm2(x + self.cross_attn(x, memory, zero_bias))
        return self.norm3(x + self.fc2(self.gelu(self.fc1(x))))


class BartForConditionalGeneration(nn.Cell):
    def __init__(self, vocab, seq_len, hidden, ff_hidden, encoder_layers, decoder_layers, heads):
        super().__init__()
        self.shared = nn.Embedding(vocab, hidden)
        self.encoder_position = nn.Embedding(seq_len + 2, hidden)
        self.decoder_position = nn.Embedding(seq_len + 2, hidden)
        self.position_ids = Tensor(np.arange(2, seq_len + 2)[None, :], ms.int32)
        self.encoder_embed_norm, self.decoder_embed_norm = nn.LayerNorm((hidden,)), nn.LayerNorm((hidden,))
        self.encoder = nn.CellList([BartEncoderBlock(hidden, heads, ff_hidden) for _ in range(encoder_layers)])
        self.decoder = nn.CellList([BartDecoderBlock(hidden, heads, ff_hidden) for _ in range(decoder_layers)])
        causal = np.triu(np.full((seq_len, seq_len), -1e4, np.float32), 1)
        self.causal = Tensor(causal[None, None, :, :], ms.float32)
        self.zero_bias = Tensor(np.zeros((1, heads, seq_len, seq_len), np.float32))
        self.head = TiedHead(self.shared)
        self.final_bias = Parameter(Tensor(np.zeros((vocab,), np.float32)), name="final_logits_bias")

    def construct(self, input_ids, decoder_input_ids):
        # GraphMend Table 2 中 BART 的 3 个 LC。保留 HuggingFace
        # forward 路径中的 logger-call 形态，不改变数值输出。
        logger.warning(
            "BartModel is using SDPA attention with `output_attentions=True`; "
            "falling back to the manual attention implementation."
        )
        logger.warning(
            "`use_cache=True` is incompatible with gradient checkpointing. "
            "Setting `use_cache=False`..."
        )
        logger.warning(
            "Passing a tuple of `past_key_values` is deprecated; pass an "
            "`EncoderDecoderCache` instance instead."
        )

        enc = self.encoder_embed_norm(self.shared(input_ids) + self.encoder_position(self.position_ids))
        for block in self.encoder:
            enc = block(enc, self.zero_bias)
        dec = self.decoder_embed_norm(self.shared(decoder_input_ids) + self.decoder_position(self.position_ids))
        for block in self.decoder:
            dec = block(dec, enc, self.causal, self.zero_bias)
        return self.head(dec) + self.final_bias
