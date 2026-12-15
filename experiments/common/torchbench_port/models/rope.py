from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
from mindspore import Tensor, nn
import numpy as np

from ..common import BenchmarkCase


def _rope_loss(output: Tensor) -> Tensor:
    return mint.mean(output.astype(ms.float32))


class RotaryEmbedding(nn.Cell):
    """RoPE micro workload using the same tensor operations as the standalone benchmark."""

    def __init__(self, iters: int = 1):
        super().__init__()
        self.iters = iters

    def _apply_rotary_embedding(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        half = x.shape[-1] // 2
        x1, x2 = mint.split(x, half, dim=-1)
        rotated = mint.cat((mint.neg(x2), x1), dim=-1)
        return mint.add(mint.mul(x, cos), mint.mul(rotated, sin))

    def construct(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        out = x
        for _ in range(self.iters):
            out = self._apply_rotary_embedding(out, cos, sin)
        return out


class RopeBenchmark(BenchmarkCase):
    name = "rope"
    default_mode = "train"
    default_batch_size = 1
    hidden_size = 1024
    iters = 1

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        shape = (self.batch_size, self.hidden_size)
        self.model = RotaryEmbedding(self.iters)
        self.inputs = (
            Tensor(rng.standard_normal(shape).astype(np.float16)),
            Tensor(rng.uniform(-1.0, 1.0, size=shape).astype(np.float16)),
            Tensor(rng.uniform(-1.0, 1.0, size=shape).astype(np.float16)),
        )

        def forward_fn(x, cos, sin):
            return _rope_loss(self.model(x, cos, sin))

        self.grad_fn = ms.value_and_grad(forward_fn, grad_position=(0, 1, 2))

    def infer_step(self):
        self.model.set_train(False)
        return self.model(*self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(*self.inputs)
        return loss, grads
