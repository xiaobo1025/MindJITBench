from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase


class Mlp(nn.Cell):
    def __init__(self, dims: list[int], final_sigmoid: bool = False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(mint.nn.Linear(dims[i], dims[i + 1]))
            if i != len(dims) - 2:
                layers.append(nn.ReLU())
            elif final_sigmoid:
                layers.append(nn.Sigmoid())
        self.net = nn.SequentialCell(*layers)

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x)


class DlrmNet(nn.Cell):
    def __init__(self, tables: int = 8, vocab_size: int = 100000, emb_dim: int = 64):
        super().__init__()
        self.tables = tables
        self.embeddings = nn.CellList([nn.Embedding(vocab_size, emb_dim) for _ in range(tables)])
        self.bot = Mlp([512, 512, emb_dim])
        interaction_dim = (tables + 1) * (tables + 1)
        self.top = Mlp([interaction_dim + emb_dim, 1024, 1024, 1024, 1], final_sigmoid=True)

    def construct(self, dense: Tensor, sparse: Tensor) -> Tensor:
        dense_feature = self.bot(dense)
        features = [dense_feature]
        for i in range(self.tables):
            emb = self.embeddings[i](sparse[:, i, :])
            features.append(mint.mean(emb, dim=1))
        stacked = mint.stack(features, dim=1)
        interactions = mint.matmul(stacked, stacked.transpose((0, 2, 1))).reshape((dense.shape[0], -1))
        top_input = mint.cat((dense_feature, interactions), dim=1)
        return self.top(top_input)


class DlrmBenchmark(BenchmarkCase):
    name = "dlrm"
    default_mode = "infer"
    default_batch_size = 2048

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.tables = 8
        self.lookups = 100
        self.vocab_size = 100000
        self.model = DlrmNet(self.tables, self.vocab_size)
        self.dense = Tensor(rng.standard_normal((self.batch_size, 512)), ms.float32)
        self.sparse = Tensor(
            rng.integers(0, self.vocab_size, size=(self.batch_size, self.tables, self.lookups)),
            ms.int32,
        )
        self.targets = Tensor(rng.random((self.batch_size, 1)), ms.float32)
        self.loss = nn.BCELoss(reduction="mean")
        self.learning_rate = 0.01
        self.params = ParameterTuple(self.model.trainable_params())

        def forward_fn(dense, sparse, targets):
            return self.loss(self.model(dense, sparse), targets)

        self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.dense, self.sparse)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.dense, self.sparse, self.targets)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss
