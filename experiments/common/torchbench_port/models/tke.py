from __future__ import annotations

import math

import mindspore as ms
import mindspore.mint as mint
from mindspore import Tensor, nn
import numpy as np

from ..common import BenchmarkCase


def _tke_loss(output):
    return mint.mean(output.astype(ms.float32))


def _shape_from_size(size: int) -> tuple[int, int, int]:
    root = size ** (1.0 / 3.0)
    return math.ceil(2 * root), math.ceil(2 * root), math.ceil(0.25 * root)


class TurbulentKineticEnergy(nn.Cell):
    """Representative MindSpore port of the TKE stencil-style tensor workload."""

    def construct(self, u: Tensor, v: Tensor, w: Tensor, tke: Tensor, mask: Tensor) -> Tensor:
        tau = 0
        u0 = u[:, :, :, tau]
        v0 = v[:, :, :, tau]
        w0 = w[:, :, :, tau]
        e0 = mint.sqrt(mint.maximum(tke[:, :, :, tau], Tensor(0.0, ms.float32)))

        du = u0[3:-1, 2:-2, :] - u0[2:-2, 2:-2, :]
        dv = v0[2:-2, 3:-1, :] - v0[2:-2, 2:-2, :]
        dw = w0[2:-2, 2:-2, 1:] - w0[2:-2, 2:-2, :-1]
        center = e0[2:-2, 2:-2, :]
        vertical = mint.cat((dw[:, :, :1], dw), dim=2)
        tendency = center + 0.1 * du + 0.1 * dv + 0.05 * vertical
        return tendency * mask[2:-2, 2:-2, :]


class TkeBenchmark(BenchmarkCase):
    name = "tke"
    default_mode = "infer"
    default_batch_size = 1048576

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        shape = _shape_from_size(self.batch_size)
        self.model = TurbulentKineticEnergy()
        self.inputs = (
            Tensor(rng.standard_normal((*shape, 3)), ms.float32),
            Tensor(rng.standard_normal((*shape, 3)), ms.float32),
            Tensor(rng.standard_normal((*shape, 3)), ms.float32),
            Tensor(np.abs(rng.standard_normal((*shape, 3))), ms.float32),
            Tensor((rng.random(shape) < 0.8).astype(np.float32), ms.float32),
        )
        if self.mode == "train":
            def forward_fn(u, v, w, tke, mask):
                return _tke_loss(self.model(u, v, w, tke, mask))
            self.grad_fn = ms.value_and_grad(forward_fn, grad_position=(0, 1, 2, 3))

    def infer_step(self):
        return self.model(*self.inputs)

    def train_step(self):
        loss, grads = self.grad_fn(*self.inputs)
        return loss
