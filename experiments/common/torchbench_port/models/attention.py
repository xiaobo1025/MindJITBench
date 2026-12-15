from __future__ import annotations

import math

import mindspore.mint as mint
from mindspore import Tensor, nn


class MultiHeadAttention(nn.Cell):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.q = mint.nn.Linear(hidden, hidden)
        self.k = mint.nn.Linear(hidden, hidden)
        self.v = mint.nn.Linear(hidden, hidden)
        self.out = mint.nn.Linear(hidden, hidden)
        self.softmax = nn.Softmax(axis=-1)

    def _split(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        return x.reshape((bsz, seq_len, self.heads, self.head_dim)).transpose((0, 2, 1, 3))

    def construct(self, query: Tensor, key_value: Tensor) -> Tensor:
        q = self._split(self.q(query))
        k = self._split(self.k(key_value))
        v = self._split(self.v(key_value))
        bsz, _, q_len, _ = q.shape
        kv_len = k.shape[2]
        q_flat = q.reshape((-1, q_len, self.head_dim))
        k_flat = k.reshape((-1, kv_len, self.head_dim))
        v_flat = v.reshape((-1, kv_len, self.head_dim))
        scores = mint.bmm(q_flat, k_flat.transpose((0, 2, 1))) / math.sqrt(self.head_dim)
        attn = self.softmax(scores)
        context = mint.bmm(attn, v_flat)
        context = context.reshape((bsz, self.heads, q_len, self.head_dim))
        context = context.transpose((0, 2, 1, 3)).reshape((bsz, q_len, self.hidden))
        return self.out(context)


class TransformerEncoderBlock(nn.Cell):
    def __init__(self, hidden: int, heads: int, ff_hidden: int):
        super().__init__()
        self.attn = MultiHeadAttention(hidden, heads)
        self.norm1 = nn.LayerNorm((hidden,))
        self.ff = nn.SequentialCell(
            mint.nn.Linear(hidden, ff_hidden),
            nn.GELU(),
            mint.nn.Linear(ff_hidden, hidden),
        )
        self.norm2 = nn.LayerNorm((hidden,))

    def construct(self, x: Tensor) -> Tensor:
        x = self.norm1(x + self.attn(x, x))
        return self.norm2(x + self.ff(x))


class TransformerDecoderBlock(nn.Cell):
    def __init__(self, hidden: int, heads: int, ff_hidden: int):
        super().__init__()
        self.self_attn = MultiHeadAttention(hidden, heads)
        self.cross_attn = MultiHeadAttention(hidden, heads)
        self.norm1 = nn.LayerNorm((hidden,))
        self.norm2 = nn.LayerNorm((hidden,))
        self.ff = nn.SequentialCell(
            mint.nn.Linear(hidden, ff_hidden),
            nn.GELU(),
            mint.nn.Linear(ff_hidden, hidden),
        )
        self.norm3 = nn.LayerNorm((hidden,))

    def construct(self, x: Tensor, memory: Tensor) -> Tensor:
        x = self.norm1(x + self.self_attn(x, x))
        x = self.norm2(x + self.cross_attn(x, memory))
        return self.norm3(x + self.ff(x))
