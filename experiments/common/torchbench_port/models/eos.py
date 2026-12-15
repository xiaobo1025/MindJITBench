from __future__ import annotations

import math

import mindspore as ms
import mindspore.mint as mint
from mindspore import Tensor, nn
import numpy as np

from ..common import BenchmarkCase


def _eos_loss(output):
    return mint.mean(output.astype(ms.float32))


def _shape_from_size(size: int) -> tuple[int, int, int]:
    root = size ** (1.0 / 3.0)
    return math.ceil(2 * root), math.ceil(2 * root), math.ceil(0.25 * root)


class EquationOfState(nn.Cell):
    """MindSpore tensor kernel matching the EOS benchmark's operation mix."""

    def construct(self, salinity: Tensor, temperature: Tensor, pressure: Tensor) -> Tensor:
        sa = salinity
        ct = temperature
        p = pressure
        sqrt_sa = mint.sqrt(sa)
        rho = (
            999.842
            + 6.793952e-2 * ct
            - 9.09529e-3 * ct**2
            + 1.001685e-4 * ct**3
            - 1.120083e-6 * ct**4
            + 6.536332e-9 * ct**5
            + sa * (0.824493 - 4.0899e-3 * ct + 7.6438e-5 * ct**2 - 8.2467e-7 * ct**3)
            + sqrt_sa * sa * (-5.72466e-3 + 1.0227e-4 * ct - 1.6546e-6 * ct**2)
            + 4.8314e-4 * sa**2
        )
        bulk = 19652.21 + 148.4206 * ct - 2.327105 * ct**2 + 1.360477e-2 * ct**3
        return (rho / (1.0 - p / bulk)) * mint.log1p(pressure * 1.0e-4)


class EosBenchmark(BenchmarkCase):
    name = "eos"
    default_mode = "infer"
    default_batch_size = 1048576

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        shape = _shape_from_size(self.batch_size)
        self.model = EquationOfState()
        self.inputs = (
            Tensor(rng.uniform(1e-2, 10.0, size=shape), ms.float32),
            Tensor(rng.uniform(-12.0, 20.0, size=shape), ms.float32),
            Tensor(rng.uniform(0.0, 1000.0, size=(1, 1, shape[-1])), ms.float32),
        )
        if self.mode == "train":
            def forward_fn(salinity, temperature, pressure):
                return _eos_loss(self.model(salinity, temperature, pressure))
            self.grad_fn = ms.value_and_grad(forward_fn, grad_position=(0, 1, 2))

    def infer_step(self):
        return self.model(*self.inputs)

    def train_step(self):
        loss, grads = self.grad_fn(*self.inputs)
        return loss
