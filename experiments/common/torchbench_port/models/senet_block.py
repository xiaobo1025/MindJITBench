"""SENet block benchmark: SE attention (squeeze-excite) with residual."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Parameter, ParameterTuple, Tensor, nn

from ..common import BenchmarkCase

BATCH, C, H, W = 4, 32, 28, 28
NP_DTYPE = np.float16


class SENetBlockNet(nn.Cell):
    def __init__(self, channels: int = C):
        super().__init__()
        rng_w1 = np.random.default_rng(1)
        rng_b1 = np.random.default_rng(2)
        rng_w2 = np.random.default_rng(3)
        rng_b2 = np.random.default_rng(4)
        rng_ws = np.random.default_rng(5)
        rng_bs = np.random.default_rng(6)
        rng_fc1 = np.random.default_rng(7)
        rng_fc2 = np.random.default_rng(8)

        self.w1 = Parameter(Tensor((rng_w1.standard_normal((channels, channels, 3, 3)) * 0.02).astype(NP_DTYPE)))
        self.b1 = Parameter(Tensor((rng_b1.standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.w2 = Parameter(Tensor((rng_w2.standard_normal((channels, channels, 3, 3)) * 0.02).astype(NP_DTYPE)))
        self.b2 = Parameter(Tensor((rng_b2.standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.w_skip = Parameter(Tensor((rng_ws.standard_normal((channels, channels, 1, 1)) * 0.02).astype(NP_DTYPE)))
        self.b_skip = Parameter(Tensor((rng_bs.standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.fc1 = Parameter(Tensor((rng_fc1.standard_normal((channels, channels // 4)) * 0.02).astype(NP_DTYPE)))
        self.fc2 = Parameter(Tensor((rng_fc2.standard_normal((channels // 4, channels)) * 0.02).astype(NP_DTYPE)))

    def construct(self, x: Tensor) -> Tensor:
        skip = mint_nn.conv2d(x, self.w_skip, self.b_skip, 1, 0, 1, 1)
        main = mint_nn.relu(mint_nn.conv2d(x, self.w1, self.b1, 1, 1, 1, 1))
        main = mint_nn.conv2d(main, self.w2, self.b2, 1, 1, 1, 1)
        merged = mint.add(main, skip)
        squeezed = mint.mean(mint.mean(merged, dim=3), dim=2)
        excite = mint_nn.relu(mint.matmul(squeezed, self.fc1))
        excite = mint_nn.sigmoid(mint.matmul(excite, self.fc2))
        scaled = mint.mul(merged, mint.unsqueeze(mint.unsqueeze(excite, -1), -1))
        return mint_nn.relu(scaled)


def _randn(shape, rng, scale=0.02):
    return Tensor((rng.standard_normal(shape) * scale).astype(NP_DTYPE))


def _bias(size, rng, scale=0.01):
    return Tensor((rng.standard_normal((size,)) * scale).astype(NP_DTYPE))


def _conv2d(x, weight, bias, padding=0):
    return mint_nn.conv2d(x, weight, bias, 1, padding, 1, 1)


def _linear(x, weight):
    return mint.matmul(x, weight)


def _global_avg_2d(x):
    return mint.mean(mint.mean(x, dim=3), dim=2)


def _expand_channel_weights(x):
    return mint.unsqueeze(mint.unsqueeze(x, -1), -1)


class SENetBlockBenchmark(BenchmarkCase):
    name = "senet_block"
    default_mode = "infer"
    default_batch_size = 4
    reorder_window_size = 8

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(42)
        self.x = _randn((self.batch_size, C, H, W), rng)
        self._cost_json = "/home/ma-user/work/ms_2.8.0_aclgraph_port/benchmarks/examples/senet_block/compact_costs_4x32x28x28_se.json"

        self.model = SENetBlockNet(C)
        self.inputs = (self.x,)

        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())

            def forward_fn(x):
                out = self.model(x)
                return mint.mean(out.astype(ms.float32))

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)
        else:
            self.w1 = _randn((C, C, 3, 3), np.random.default_rng(1))
            self.b1 = _bias(C, np.random.default_rng(2))
            self.w2 = _randn((C, C, 3, 3), np.random.default_rng(3))
            self.b2 = _bias(C, np.random.default_rng(4))
            self.w_skip = _randn((C, C, 1, 1), np.random.default_rng(5))
            self.b_skip = _bias(C, np.random.default_rng(6))
            self.fc1 = _randn((C, C // 4), np.random.default_rng(7))
            self.fc2 = _randn((C // 4, C), np.random.default_rng(8))

    def infer_step(self):
        x = self.x
        skip = _conv2d(x, self.w_skip, self.b_skip, padding=0)
        main = mint_nn.relu(_conv2d(x, self.w1, self.b1, padding=1))
        main = _conv2d(main, self.w2, self.b2, padding=1)
        merged = mint.add(main, skip)
        squeezed = _global_avg_2d(merged)
        excite = mint_nn.relu(_linear(squeezed, self.fc1))
        excite = mint_nn.sigmoid(_linear(excite, self.fc2))
        scaled = mint.mul(merged, _expand_channel_weights(excite))
        return mint_nn.relu(scaled)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.x)
        return loss, grads
