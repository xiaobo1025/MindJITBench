from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase


class DeepRecommenderNet(nn.Cell):
    def __init__(self, features: int = 512):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Linear(features, 256),
            mint.nn.SELU(),
            mint.nn.Linear(256, 128),
            mint.nn.SELU(),
            mint.nn.Linear(128, 256),
            mint.nn.SELU(),
            mint.nn.Linear(256, features),
        )

    def construct(self, ratings: Tensor) -> Tensor:
        return self.net(ratings)


class _DeepRecommenderBenchmark(BenchmarkCase):
    features = 512

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = DeepRecommenderNet(self.features)
        self.inputs = Tensor(rng.random((self.batch_size, self.features)), ms.float32)
        self.targets = Tensor(rng.random((self.batch_size, self.features)), ms.float32)
        self.learning_rate = 0.005
        self.params = ParameterTuple(self.model.trainable_params())

        def forward_fn(x, y):
            diff = self.model(x) - y
            return mint.mean(diff * diff)

        self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.inputs, self.targets)
        return loss, grads


class DeepRecommenderBenchmark(_DeepRecommenderBenchmark):
    name = "deep_recommender"
    default_mode = "infer"
    default_batch_size = 256
