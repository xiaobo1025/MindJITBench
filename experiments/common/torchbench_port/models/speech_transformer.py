from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase
from .attention import TransformerDecoderBlock, TransformerEncoderBlock


class SpeechTransformerNet(nn.Cell):
    def __init__(
        self,
        feature_dim: int = 80,
        src_len: int = 128,
        tgt_len: int = 32,
        vocab_size: int = 4096,
        hidden: int = 256,
    ):
        super().__init__()
        self.src_len = src_len
        self.tgt_len = tgt_len
        self.input_proj = mint.nn.Linear(feature_dim, hidden)
        self.src_pos = nn.Embedding(src_len, hidden)
        self.tgt_tok = nn.Embedding(vocab_size, hidden)
        self.tgt_pos = nn.Embedding(tgt_len, hidden)
        self.encoder = nn.SequentialCell(
            TransformerEncoderBlock(hidden, 4, 1024),
            TransformerEncoderBlock(hidden, 4, 1024),
        )
        self.decoder0 = TransformerDecoderBlock(hidden, 4, 1024)
        self.decoder1 = TransformerDecoderBlock(hidden, 4, 1024)
        self.proj = mint.nn.Linear(hidden, vocab_size)
        self.src_positions = Tensor(np.arange(src_len), ms.int32)
        self.tgt_positions = Tensor(np.arange(tgt_len), ms.int32)

    def construct(self, features: Tensor, tokens: Tensor) -> Tensor:
        memory = self.input_proj(features) + self.src_pos(self.src_positions)
        memory = self.encoder(memory)
        x = self.tgt_tok(tokens) + self.tgt_pos(self.tgt_positions)
        x = self.decoder0(x, memory)
        x = self.decoder1(x, memory)
        return self.proj(x)


class SpeechTransformerBenchmark(BenchmarkCase):
    name = "speech_transformer"
    default_mode = "infer"
    default_batch_size = 1

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.vocab_size = 4096
        self.tgt_len = 32
        self.model = SpeechTransformerNet(vocab_size=self.vocab_size, tgt_len=self.tgt_len)
        self.features = Tensor(rng.standard_normal((self.batch_size, 128, 80)), ms.float32)
        self.tokens = Tensor(rng.integers(0, self.vocab_size, size=(self.batch_size, self.tgt_len)), ms.int32)
        self.labels = Tensor(rng.integers(0, self.vocab_size, size=(self.batch_size, self.tgt_len)), ms.int32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.learning_rate = 1e-3

            def forward_fn(features, tokens, labels):
                logits = self.model(features, tokens)
                return mint_nn.cross_entropy(logits.reshape((-1, self.vocab_size)), labels.reshape((-1,)))

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.features, self.tokens)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.features, self.tokens, self.labels)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss
