"""Complete HuggingFace workloads from benchmarks/dynamo."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn

from common.torchbench_port.common import BenchmarkCase
from benchmark_models.torchbench.models.hf_full_models import (
    Gpt2LanguageModel, MaskedLanguageModel,
)


class _MaskedLmBenchmark(BenchmarkCase):
    default_mode = "infer"
    vocab_size, seq_len = 30522, 512
    layers, hidden, heads, ff_hidden = 12, 768, 12, 3072
    type_vocab_size = 2

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = MaskedLanguageModel(
            self.vocab_size, self.seq_len, self.hidden, self.layers,
            self.heads, self.ff_hidden, type_vocab_size=self.type_vocab_size,
        )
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


class DistillGpt2Benchmark(_MaskedLmBenchmark):
    name, default_batch_size = "DistillGPT2", 32
    vocab_size, seq_len = 50257, 512

    def __init__(self, mode=None, batch_size=None):
        BenchmarkCase.__init__(self, mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = Gpt2LanguageModel(
            vocab_size=self.vocab_size, seq_len=self.seq_len, hidden=768, layers=6, heads=12
        )
        self.tokens = Tensor(
            rng.integers(0, self.vocab_size, (self.batch_size, self.seq_len)), ms.int32
        )
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.grad_fn = ms.value_and_grad(
                lambda x: mint.mean(self.model(x) ** 2), None, self.params
            )


class BertForMaskedLmBenchmark(_MaskedLmBenchmark):
    name, default_batch_size = "BertForMaskedLM", 32


class DistilBertForMaskedLmBenchmark(_MaskedLmBenchmark):
    name, default_batch_size = "DistilBertForMaskedLM", 256
    layers, type_vocab_size = 6, 0
