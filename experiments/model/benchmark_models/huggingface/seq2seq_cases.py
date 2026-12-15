"""T5/BART HuggingFace 完整模型 benchmark case。"""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor

from common.torchbench_port.common import BenchmarkCase
from .seq2seq_models import T5ForConditionalGeneration, BartForConditionalGeneration


class _Seq2SeqCase(BenchmarkCase):
    default_mode = "infer"
    default_batch_size = 1
    seq_len = 1024

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        ids = rng.integers(0, self.vocab_size, (self.batch_size, self.seq_len), dtype=np.int32)
        if getattr(self, "eos_token_id", None) is not None:
            ids[:, -1] = self.eos_token_id
        self.input_ids = Tensor(ids, ms.int32)
        self.decoder_input_ids = Tensor(ids.copy(), ms.int32)
        self.model = self.create_model()
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.grad_fn = ms.value_and_grad(
                lambda x, y: mint.mean(self.model(x, y) ** 2), None, self.params
            )

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.input_ids, self.decoder_input_ids)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.input_ids, self.decoder_input_ids)
        return loss


class T5SmallBenchmark(_Seq2SeqCase):
    name, default_batch_size = "t5-small", 8
    vocab_size = 32128

    def create_model(self):
        return T5ForConditionalGeneration(32128, 1024, 512, 2048, 6, 8, 64)


class T5BaseBenchmark(_Seq2SeqCase):
    name = "t5-base"
    vocab_size = 32128

    def create_model(self):
        return T5ForConditionalGeneration(32128, 1024, 768, 3072, 12, 12, 64)


class BartBaseBenchmark(_Seq2SeqCase):
    name = "bart-base"
    vocab_size, eos_token_id = 50265, 2

    def create_model(self):
        # GraphMend 对应的 BART DC 只在 FP16 overflow guard 中生效。
        return BartForConditionalGeneration(50265, 1024, 768, 3072, 6, 6, 12).to_float(ms.float16)


class BartLargeCnnBenchmark(_Seq2SeqCase):
    name = "bart-large-cnn"
    vocab_size, eos_token_id = 50264, 2

    def create_model(self):
        # 保留 HuggingFace workload 的 FP16 执行条件，避免 DC 被静态短路。
        return BartForConditionalGeneration(50264, 1024, 1024, 4096, 12, 12, 16).to_float(ms.float16)
