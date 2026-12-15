"""DARTS cell benchmark: 4 parallel conv branches with state evolution."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Parameter, ParameterTuple, Tensor, nn

from ..common import BenchmarkCase

BATCH, C, H, W = 4, 32, 28, 28
NP_DTYPE = np.float16


class DartsCellNet(nn.Cell):
    def __init__(self, channels: int = C):
        super().__init__()
        self.w0 = Parameter(Tensor((np.random.default_rng(1).standard_normal((channels, channels, 3, 3)) * 0.02).astype(NP_DTYPE)))
        self.b0 = Parameter(Tensor((np.random.default_rng(2).standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.w1 = Parameter(Tensor((np.random.default_rng(3).standard_normal((channels, channels, 3, 3)) * 0.02).astype(NP_DTYPE)))
        self.b1 = Parameter(Tensor((np.random.default_rng(4).standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.w2 = Parameter(Tensor((np.random.default_rng(5).standard_normal((channels, channels, 1, 1)) * 0.02).astype(NP_DTYPE)))
        self.b2 = Parameter(Tensor((np.random.default_rng(6).standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.w3 = Parameter(Tensor((np.random.default_rng(7).standard_normal((channels, channels, 5, 5)) * 0.02).astype(NP_DTYPE)))
        self.b3 = Parameter(Tensor((np.random.default_rng(8).standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.proj = Parameter(Tensor((np.random.default_rng(9).standard_normal((channels, channels * 2, 1, 1)) * 0.02).astype(NP_DTYPE)))
        self.proj_b = Parameter(Tensor((np.random.default_rng(10).standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))

    def construct(self, x0: Tensor, x1: Tensor) -> Tensor:
        node2 = mint.add(
            mint_nn.relu(mint_nn.conv2d(x0, self.w0, self.b0, 1, 1, 1, 1)),
            mint_nn.relu(mint_nn.conv2d(x1, self.w1, self.b1, 1, 1, 1, 1)),
        )
        node3 = mint.add(
            mint_nn.relu(mint_nn.conv2d(x0, self.w2, self.b2, 1, 0, 1, 1)),
            mint_nn.relu(mint_nn.conv2d(x1, self.w3, self.b3, 1, 2, 1, 1)),
        )
        merged = mint.cat((node2, node3), dim=1)
        return mint_nn.conv2d(merged, self.proj, self.proj_b, 1, 0, 1, 1)


def _randn(shape, rng, scale=0.02):
    return Tensor((rng.standard_normal(shape) * scale).astype(NP_DTYPE))


def _bias(size, rng, scale=0.01):
    return Tensor((rng.standard_normal((size,)) * scale).astype(NP_DTYPE))


def _conv2d(x, weight, bias, padding=0):
    return mint_nn.conv2d(x, weight, bias, 1, padding, 1, 1)


class DartsCellBenchmark(BenchmarkCase):
    name = "darts_cell"
    default_mode = "infer"
    default_batch_size = 4
    reorder_window_size = 12

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(42)
        self.x0 = _randn((self.batch_size, C, H, W), rng)
        self.x1 = _randn((self.batch_size, C, H, W), rng)
        self._cost_json = "/home/ma-user/work/ms_2.8.0_aclgraph_port/benchmarks/examples/darts_cell/compact_costs_4x32x28x28_darts.json"

        self.model = DartsCellNet(C)
        self.inputs = (self.x0, self.x1)

        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())

            def forward_fn(x0, x1):
                out = self.model(x0, x1)
                return mint.mean(out.astype(ms.float32))

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)
        else:
            self.w0 = _randn((C, C, 3, 3), np.random.default_rng(1))
            self.b0 = _bias(C, np.random.default_rng(2))
            self.w1 = _randn((C, C, 3, 3), np.random.default_rng(3))
            self.b1 = _bias(C, np.random.default_rng(4))
            self.w2 = _randn((C, C, 1, 1), np.random.default_rng(5))
            self.b2 = _bias(C, np.random.default_rng(6))
            self.w3 = _randn((C, C, 5, 5), np.random.default_rng(7))
            self.b3 = _bias(C, np.random.default_rng(8))
            self.proj = _randn((C, C * 2, 1, 1), np.random.default_rng(9))
            self.proj_b = _bias(C, np.random.default_rng(10))

    def infer_step(self):
        x0, x1 = self.x0, self.x1
        node2 = mint.add(
            mint_nn.relu(_conv2d(x0, self.w0, self.b0, padding=1)),
            mint_nn.relu(_conv2d(x1, self.w1, self.b1, padding=1)),
        )
        node3 = mint.add(
            mint_nn.relu(_conv2d(x0, self.w2, self.b2, padding=0)),
            mint_nn.relu(_conv2d(x1, self.w3, self.b3, padding=2)),
        )
        merged = mint.cat((node2, node3), dim=1)
        return _conv2d(merged, self.proj, self.proj_b, padding=0)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.x0, self.x1)
        return loss, grads
