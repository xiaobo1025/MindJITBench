"""Parallel Encoder benchmark: 4 independent FFN paths with different activations."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Parameter, ParameterTuple, Tensor, nn

from ..common import BenchmarkCase

BATCH, SEQ, HIDDEN = 4, 128, 256
NP_DTYPE = np.float16


class ParallelEncoderNet(nn.Cell):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.w1_a = Parameter(Tensor((np.random.default_rng(1).standard_normal((hidden, hidden * 2)) * 0.02).astype(NP_DTYPE)))
        self.w2_a = Parameter(Tensor((np.random.default_rng(2).standard_normal((hidden * 2, hidden)) * 0.02).astype(NP_DTYPE)))
        self.w1_b = Parameter(Tensor((np.random.default_rng(3).standard_normal((hidden, hidden * 2)) * 0.02).astype(NP_DTYPE)))
        self.w2_b = Parameter(Tensor((np.random.default_rng(4).standard_normal((hidden * 2, hidden)) * 0.02).astype(NP_DTYPE)))
        self.w1_c = Parameter(Tensor((np.random.default_rng(5).standard_normal((hidden, hidden * 2)) * 0.02).astype(NP_DTYPE)))
        self.w2_c = Parameter(Tensor((np.random.default_rng(6).standard_normal((hidden * 2, hidden)) * 0.02).astype(NP_DTYPE)))
        self.w1_d = Parameter(Tensor((np.random.default_rng(7).standard_normal((hidden, hidden * 2)) * 0.02).astype(NP_DTYPE)))
        self.w2_d = Parameter(Tensor((np.random.default_rng(8).standard_normal((hidden * 2, hidden)) * 0.02).astype(NP_DTYPE)))

    def construct(self, x: Tensor) -> Tensor:
        a = mint_nn.relu(mint.matmul(x, self.w1_a))
        a = mint.matmul(a, self.w2_a)
        b = mint_nn.gelu(mint.matmul(x, self.w1_b))
        b = mint.matmul(b, self.w2_b)
        c = mint_nn.tanh(mint.matmul(x, self.w1_c))
        c = mint.matmul(c, self.w2_c)
        d = mint_nn.silu(mint.matmul(x, self.w1_d))
        d = mint.matmul(d, self.w2_d)
        return a + b + c + d + x


def _randn(shape, rng, scale=0.02):
    return Tensor((rng.standard_normal(shape) * scale).astype(NP_DTYPE))


def _linear(x, weight):
    return mint.matmul(x, weight)


class ParallelEncoderBenchmark(BenchmarkCase):
    name = "parallel_encoder"
    default_mode = "infer"
    default_batch_size = 4
    reorder_window_size = 64

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(42)
        self.x = Tensor((rng.standard_normal((self.batch_size, SEQ, HIDDEN)) * 0.02).astype(NP_DTYPE))
        self._cost_json = "/home/ma-user/work/ms_2.8.0_aclgraph_port/benchmarks/examples/parallel_encoder/compact_costs_4x128x256_enc4.json"

        self.model = ParallelEncoderNet(HIDDEN)
        self.inputs = (self.x,)

        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())

            def forward_fn(x):
                out = self.model(x)
                return mint.mean(out.astype(ms.float32))

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)
        else:
            self.w1_a = _randn((HIDDEN, HIDDEN * 2), np.random.default_rng(1))
            self.w2_a = _randn((HIDDEN * 2, HIDDEN), np.random.default_rng(2))
            self.w1_b = _randn((HIDDEN, HIDDEN * 2), np.random.default_rng(3))
            self.w2_b = _randn((HIDDEN * 2, HIDDEN), np.random.default_rng(4))
            self.w1_c = _randn((HIDDEN, HIDDEN * 2), np.random.default_rng(5))
            self.w2_c = _randn((HIDDEN * 2, HIDDEN), np.random.default_rng(6))
            self.w1_d = _randn((HIDDEN, HIDDEN * 2), np.random.default_rng(7))
            self.w2_d = _randn((HIDDEN * 2, HIDDEN), np.random.default_rng(8))

    def infer_step(self):
        x = self.x
        a = mint_nn.relu(_linear(x, self.w1_a))
        a = _linear(a, self.w2_a)

        b = mint_nn.gelu(_linear(x, self.w1_b))
        b = _linear(b, self.w2_b)

        c = mint_nn.tanh(_linear(x, self.w1_c))
        c = _linear(c, self.w2_c)

        d = mint_nn.silu(_linear(x, self.w1_d))
        d = _linear(d, self.w2_d)

        return a + b + c + d + x

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.x)
        return loss, grads
