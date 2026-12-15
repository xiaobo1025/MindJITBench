from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
from mindspore import Parameter, ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase
from .attention import TransformerEncoderBlock


class DecoderOnlyLanguageModel(nn.Cell):
    def __init__(
        self,
        vocab_size: int = 32000,
        seq_len: int = 128,
        hidden: int = 256,
        layers: int = 4,
        heads: int = 4,
        ff_hidden: int | None = None,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(vocab_size, hidden)
        self.pos_embed = Parameter(Tensor(np.zeros((1, seq_len, hidden), dtype=np.float32)), name="pos_embed")
        ff_hidden = ff_hidden or hidden * 4
        self.blocks = nn.SequentialCell(
            *[TransformerEncoderBlock(hidden, heads, ff_hidden) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm((hidden,))
        self.lm_head = mint.nn.Linear(hidden, vocab_size)

    def construct(self, tokens: Tensor) -> Tensor:
        x = self.token_embed(tokens) + self.pos_embed
        x = self.norm(self.blocks(x))
        return self.lm_head(x)


class _LanguageBenchmark(BenchmarkCase):
    vocab_size = 32000
    seq_len = 128
    hidden = 256
    layers = 4
    heads = 4
    ff_hidden = None

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = DecoderOnlyLanguageModel(
            vocab_size=self.vocab_size,
            seq_len=self.seq_len,
            hidden=self.hidden,
            layers=self.layers,
            heads=self.heads,
            ff_hidden=self.ff_hidden,
        )
        self.tokens = Tensor(rng.integers(0, self.vocab_size, size=(self.batch_size, self.seq_len)), ms.int32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.loss_scale = Tensor(1.0 / (self.batch_size * self.seq_len * self.vocab_size), ms.float32)

            def forward_fn(tokens):
                logits = self.model(tokens)
                return mint.sum(logits * logits) * self.loss_scale

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.tokens)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.tokens)
        return loss


class SimpleGptBenchmark(_LanguageBenchmark):
    name = "simple_gpt"
    default_mode = "infer"
    default_batch_size = 2
    vocab_size = 8192
    seq_len = 128
    hidden = 192
    layers = 3
    heads = 3


class NanoGptBenchmark(_LanguageBenchmark):
    name = "nanogpt"
    default_mode = "infer"
    default_batch_size = 2
    vocab_size = 16384
    seq_len = 128
    hidden = 256
    layers = 4
    heads = 4


class ModdedNanoGptBenchmark(_LanguageBenchmark):
    name = "modded_nanogpt"
    default_mode = "infer"
    default_batch_size = 2
    vocab_size = 16384
    seq_len = 128
    hidden = 320
    layers = 4
    heads = 5
    ff_hidden = 1024

