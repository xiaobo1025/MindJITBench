from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn, ops
import numpy as np

from ..common import BenchmarkCase


class Generator(nn.Cell):
    def __init__(self, nz: int = 100, ngf: int = 64, nc: int = 3):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.ConvTranspose2d(nz, ngf * 8, 4, 1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(),
            mint.nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(),
            mint.nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(),
            mint.nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(),
            mint.nn.ConvTranspose2d(ngf, nc, 4, 2, padding=1, bias=False),
            nn.Tanh(),
        )

    def construct(self, z: Tensor) -> Tensor:
        return self.net(z)


class Discriminator(nn.Cell):
    def __init__(self, nc: int = 3, ndf: int = 64):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(nc, ndf, 4, 2, padding=1, bias=False),
            nn.LeakyReLU(0.2),
            mint.nn.Conv2d(ndf, ndf * 2, 4, 2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2),
            mint.nn.Conv2d(ndf * 2, ndf * 4, 4, 2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2),
            mint.nn.Conv2d(ndf * 4, ndf * 8, 4, 2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2),
            mint.nn.Conv2d(ndf * 8, 1, 4, 1, padding=0, bias=False),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x).view((x.shape[0], 1))


class DcganBenchmark(BenchmarkCase):
    name = "dcgan"
    default_mode = "train"
    default_batch_size = 32
    correctness_atol = 1e-5

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.generator = Generator()
        self.discriminator = Discriminator()
        self.noise = Tensor(rng.standard_normal((self.batch_size, 100, 1, 1)), ms.float32)
        self.real = Tensor(rng.standard_normal((self.batch_size, 3, 64, 64)), ms.float32)
        self.loss = nn.BCEWithLogitsLoss(reduction="mean")
        self.learning_rate = 0.0002
        self.params_d = ParameterTuple(self.discriminator.trainable_params())
        self.params_g = ParameterTuple(self.generator.trainable_params())

        def d_forward(real, noise):
            fake = ops.stop_gradient(self.generator(noise))
            real_logits = self.discriminator(real)
            fake_logits = self.discriminator(fake)
            real_labels = mint.ones_like(real_logits)
            fake_labels = mint.zeros_like(fake_logits)
            return self.loss(real_logits, real_labels) + self.loss(fake_logits, fake_labels)

        def g_forward(noise):
            fake = self.generator(noise)
            logits = self.discriminator(fake)
            return self.loss(logits, mint.ones_like(logits))

        self.d_grad = ms.value_and_grad(d_forward, None, self.params_d)
        self.g_grad = ms.value_and_grad(g_forward, None, self.params_g)

    def infer_step(self):
        self.generator.set_train(False)
        return self.generator(self.noise)

    def train_step(self):
        self.generator.set_train(False)
        self.discriminator.set_train(False)
        d_loss, d_grads = self.d_grad(self.real, self.noise)
        g_loss, g_grads = self.g_grad(self.noise)
        return d_loss + g_loss, (*d_grads, *g_grads)
