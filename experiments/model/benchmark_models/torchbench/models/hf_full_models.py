"""MindSpore ports of the four complete HuggingFace TorchBench workloads."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
from mindspore import Parameter, ParameterTuple, Tensor, nn

from common.torchbench_port.common import BenchmarkCase
from common.torchbench_port.models.attention import TransformerEncoderBlock


class TiedVocabularyHead(nn.Cell):
    def __init__(self, embedding: nn.Embedding, vocab_size: int):
        super().__init__()
        self.embedding = embedding
        self.bias = Parameter(Tensor(np.zeros((vocab_size,), np.float32)), name="output_bias")

    def construct(self, x):
        return mint.matmul(x, self.embedding.embedding_table.transpose((1, 0))) + self.bias


class MaskedLanguageModel(nn.Cell):
    """BERT-family encoder plus the masked-language-model prediction head."""
    def __init__(self, vocab_size, seq_len, hidden, layers, heads, ff_hidden,
                 position_size=None, type_vocab_size=0, position_offset=0):
        super().__init__()
        position_size = position_size or seq_len
        self.token = nn.Embedding(vocab_size, hidden)
        self.position = nn.Embedding(position_size, hidden)
        self.position_ids = Tensor(
            np.arange(position_offset, position_offset + seq_len)[None, :], ms.int32
        )
        self.token_type = nn.Embedding(type_vocab_size, hidden) if type_vocab_size else None
        self.token_type_ids = Tensor(np.zeros((1, seq_len), np.int32))
        self.embedding_norm = nn.LayerNorm((hidden,))
        self.blocks = nn.SequentialCell(*[
            TransformerEncoderBlock(hidden, heads, ff_hidden) for _ in range(layers)
        ])
        self.prediction = nn.SequentialCell(
            mint.nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm((hidden,))
        )
        self.head = TiedVocabularyHead(self.token, vocab_size)

    def encode(self, tokens):
        x = self.token(tokens) + self.position(self.position_ids)
        if self.token_type is not None:
            x = x + self.token_type(self.token_type_ids)
        return self.blocks(self.embedding_norm(x))

    def construct(self, tokens):
        return self.head(self.prediction(self.encode(tokens)))


class Gpt2LanguageModel(nn.Cell):
    """GPT-2 base-sized decoder-only language model with tied token/output weights."""
    def __init__(self, vocab_size=50257, seq_len=1024, hidden=768, layers=12, heads=12):
        super().__init__()
        self.token = nn.Embedding(vocab_size, hidden)
        self.position = nn.Embedding(seq_len, hidden)
        self.position_ids = Tensor(np.arange(seq_len)[None, :], ms.int32)
        self.blocks = nn.SequentialCell(*[
            TransformerEncoderBlock(hidden, heads, hidden * 4) for _ in range(layers)
        ])
        self.norm = nn.LayerNorm((hidden,))
        self.head = TiedVocabularyHead(self.token, vocab_size)

    def encode(self, tokens):
        x = self.token(tokens) + self.position(self.position_ids)
        return self.norm(self.blocks(x))

    def construct(self, tokens):
        return self.head(self.encode(tokens))


class _HfBenchmark(BenchmarkCase):
    default_mode, default_batch_size = "infer", 1
    vocab_size, seq_len = 30522, 512

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = self.create_model()
        self.tokens = Tensor(
            rng.integers(0, self.vocab_size, (self.batch_size, self.seq_len)), ms.int32
        )
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.grad_fn = ms.value_and_grad(
                lambda x: mint.mean(self.model(x) ** 2), None, self.params
            )

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.tokens)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.tokens)
        return loss


class HfBertBenchmark(_HfBenchmark):
    name = "hf_Bert"
    def create_model(self):
        return MaskedLanguageModel(30522, 512, 768, 12, 12, 3072, type_vocab_size=2)


class HfDistilBertBenchmark(_HfBenchmark):
    name = "hf_DistilBert"
    def create_model(self):
        return MaskedLanguageModel(30522, 512, 768, 6, 12, 3072)


class HfRobertaBaseBenchmark(_HfBenchmark):
    name = "hf_Roberta_base"
    vocab_size = 250002
    def create_model(self):
        return MaskedLanguageModel(250002, 512, 768, 12, 12, 3072,
                                   position_size=514, type_vocab_size=1, position_offset=2)


class HfGpt2Benchmark(_HfBenchmark):
    name = "hf_GPT2"
    vocab_size, seq_len = 50257, 1024
    def create_model(self):
        return Gpt2LanguageModel()
