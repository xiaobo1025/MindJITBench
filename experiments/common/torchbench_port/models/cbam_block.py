"""CBAM block benchmark: Channel + Spatial attention with residual."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Parameter, ParameterTuple, Tensor, nn

from ..common import BenchmarkCase

BATCH, C, H, W = 4, 32, 28, 28
NP_DTYPE = np.float16


class CbamBlockNet(nn.Cell):
    def __init__(self, channels: int = C):
        super().__init__()
        self.w = Parameter(Tensor((np.random.default_rng(1).standard_normal((channels, channels, 3, 3)) * 0.02).astype(NP_DTYPE)))
        self.b = Parameter(Tensor((np.random.default_rng(2).standard_normal((channels,)) * 0.01).astype(NP_DTYPE)))
        self.fc1 = Parameter(Tensor((np.random.default_rng(3).standard_normal((channels, channels // 4)) * 0.02).astype(NP_DTYPE)))
        self.fc2 = Parameter(Tensor((np.random.default_rng(4).standard_normal((channels // 4, channels)) * 0.02).astype(NP_DTYPE)))
        self.spatial_w = Parameter(Tensor((np.random.default_rng(5).standard_normal((1, 2, 3, 3)) * 0.02).astype(NP_DTYPE)))
        self.spatial_b = Parameter(Tensor((np.random.default_rng(6).standard_normal((1,)) * 0.01).astype(NP_DTYPE)))

    def construct(self, x: Tensor) -> Tensor:
        features = mint_nn.relu(mint_nn.conv2d(x, self.w, self.b, 1, 1, 1, 1))
        avg_pool = mint.mean(mint.mean(features, dim=3), dim=2)
        max_pool = mint.amax(mint.amax(features, dim=3), dim=2)
        avg_hidden = mint_nn.relu(mint.matmul(avg_pool, self.fc1))
        max_hidden = mint_nn.relu(mint.matmul(max_pool, self.fc1))
        avg_gate = mint.matmul(avg_hidden, self.fc2)
        max_gate = mint.matmul(max_hidden, self.fc2)
        channel_gate = mint_nn.sigmoid(mint.add(avg_gate, max_gate))
        channel_refined = mint.mul(features, mint.unsqueeze(mint.unsqueeze(channel_gate, -1), -1))
        spatial_avg = mint.mean(channel_refined, dim=1, keepdim=True)
        spatial_max = mint.amax(channel_refined, dim=1, keepdim=True)
        spatial_cat = mint.cat((spatial_avg, spatial_max), dim=1)
        spatial_map = mint_nn.sigmoid(mint_nn.conv2d(spatial_cat, self.spatial_w, self.spatial_b, 1, 1, 1, 1))
        refined = mint.mul(channel_refined, spatial_map)
        return mint.add(x, refined)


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


def _global_max_2d(x):
    return mint.amax(mint.amax(x, dim=3), dim=2)


def _expand_channel_weights(x):
    return mint.unsqueeze(mint.unsqueeze(x, -1), -1)


class CbamBlockBenchmark(BenchmarkCase):
    name = "cbam_block"
    default_mode = "infer"
    default_batch_size = 4
    reorder_window_size = 10

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(42)
        self.x = _randn((self.batch_size, C, H, W), rng)
        self._cost_json = "/home/ma-user/work/ms_2.8.0_aclgraph_port/benchmarks/examples/cbam_block/compact_costs_4x32x28x28_cbam.json"

        self.model = CbamBlockNet(C)
        self.inputs = (self.x,)

        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())

            def forward_fn(x):
                out = self.model(x)
                return mint.mean(out.astype(ms.float32))

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)
        else:
            self.w = _randn((C, C, 3, 3), np.random.default_rng(1))
            self.b = _bias(C, np.random.default_rng(2))
            self.fc1 = _randn((C, C // 4), np.random.default_rng(3))
            self.fc2 = _randn((C // 4, C), np.random.default_rng(4))
            self.spatial_w = _randn((1, 2, 3, 3), np.random.default_rng(5))
            self.spatial_b = _bias(1, np.random.default_rng(6))

    def infer_step(self):
        x = self.x
        features = mint_nn.relu(_conv2d(x, self.w, self.b, padding=1))
        avg_pool = _global_avg_2d(features)
        max_pool = _global_max_2d(features)
        avg_hidden = mint_nn.relu(_linear(avg_pool, self.fc1))
        max_hidden = mint_nn.relu(_linear(max_pool, self.fc1))
        avg_gate = _linear(avg_hidden, self.fc2)
        max_gate = _linear(max_hidden, self.fc2)
        channel_gate = mint_nn.sigmoid(mint.add(avg_gate, max_gate))
        channel_refined = mint.mul(features, _expand_channel_weights(channel_gate))
        spatial_avg = mint.mean(channel_refined, dim=1, keepdim=True)
        spatial_max = mint.amax(channel_refined, dim=1, keepdim=True)
        spatial_cat = mint.cat((spatial_avg, spatial_max), dim=1)
        spatial_map = mint_nn.sigmoid(_conv2d(spatial_cat, self.spatial_w, self.spatial_b, padding=1))
        refined = mint.mul(channel_refined, spatial_map)
        return mint.add(x, refined)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.x)
        return loss, grads
