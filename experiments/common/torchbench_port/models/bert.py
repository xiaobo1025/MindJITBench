from __future__ import annotations

import math

import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase


class MultiHeadSelfAttention(nn.Cell):
    def __init__(self, hidden: int = 256, heads: int = 4):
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

    def construct(self, x: Tensor) -> Tensor:
        q = self._split(self.q(x))
        k = self._split(self.k(x))
        v = self._split(self.v(x))
        bsz, _, seq_len, _ = q.shape
        q_flat = q.reshape((-1, seq_len, self.head_dim))
        k_flat = k.reshape((-1, seq_len, self.head_dim))
        v_flat = v.reshape((-1, seq_len, self.head_dim))
        scores = mint.bmm(q_flat, k_flat.transpose((0, 2, 1))) / math.sqrt(self.head_dim)
        attn = self.softmax(scores)
        context = mint.bmm(attn, v_flat)
        context = context.reshape((bsz, self.heads, seq_len, self.head_dim))
        context = context.transpose((0, 2, 1, 3)).reshape((bsz, seq_len, self.hidden))
        return self.out(context)


class TransformerBlock(nn.Cell):
    def __init__(self, hidden: int = 256, heads: int = 4, ff_hidden: int = 1024):
        super().__init__()
        self.attn = MultiHeadSelfAttention(hidden, heads)
        self.norm1 = nn.LayerNorm((hidden,))
        self.ff = nn.SequentialCell(
            mint.nn.Linear(hidden, ff_hidden),
            nn.GELU(),
            mint.nn.Linear(ff_hidden, hidden),
        )
        self.norm2 = nn.LayerNorm((hidden,))

    def construct(self, x: Tensor) -> Tensor:
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.ff(x))


class MiniBert(nn.Cell):
    def __init__(self, vocab_size: int = 20000, seq_len: int = 128, hidden: int = 256, layers: int = 4):
        super().__init__()
        self.seq_len = seq_len
        self.token = nn.Embedding(vocab_size, hidden)
        self.segment = nn.Embedding(2, hidden)
        self.position = nn.Embedding(seq_len, hidden)
        self.blocks = nn.SequentialCell(*[TransformerBlock(hidden) for _ in range(layers)])
        self.next_sentence = mint.nn.Linear(hidden, 2)
        self.mask_lm = mint.nn.Linear(hidden, vocab_size)
        self.pos_ids = Tensor(np.arange(seq_len), ms.int32)

    def construct(self, token_ids: Tensor, segment_ids: Tensor):
        x = self.token(token_ids) + self.segment(segment_ids) + self.position(self.pos_ids)
        x = self.blocks(x)
        return self.next_sentence(x[:, 0, :]), self.mask_lm(x)


def _nll_loss_from_logits(logits: Tensor, labels: Tensor) -> Tensor:
    return mint_nn.cross_entropy(logits, labels)


class BertBenchmark(BenchmarkCase):
    name = "bert"
    default_mode = "train"
    default_batch_size = 16

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.vocab_size = 20000
        self.seq_len = 128
        self.model = MiniBert(self.vocab_size, self.seq_len)
        self.token_ids = Tensor(rng.integers(0, self.vocab_size, size=(self.batch_size, self.seq_len)), ms.int32)
        self.segment_ids = Tensor(rng.integers(0, 2, size=(self.batch_size, self.seq_len)), ms.int32)
        self.is_next = Tensor(rng.integers(0, 2, size=(self.batch_size,)), ms.int32)
        self.mask_labels = Tensor(rng.integers(0, self.vocab_size, size=(self.batch_size, self.seq_len)), ms.int32)
        self.learning_rate = 1.0e-3
        self.params = ParameterTuple(self.model.trainable_params())

        def forward_fn(tokens, segments, is_next, labels):
            next_logits, lm_logits = self.model(tokens, segments)
            cls_loss = _nll_loss_from_logits(next_logits, is_next)
            lm_loss = _nll_loss_from_logits(
                lm_logits.reshape((-1, self.vocab_size)),
                labels.reshape((-1,)),
            )
            return cls_loss + lm_loss

        self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.token_ids, self.segment_ids)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.token_ids, self.segment_ids, self.is_next, self.mask_labels)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss
