from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase


class GenConv(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            mint.nn.ReLU(),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x)


class ResidualConvBlock(nn.Cell):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.SequentialCell(
            GenConv(channels, channels),
            mint.nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = mint.nn.ReLU()

    def construct(self, x: Tensor) -> Tensor:
        return self.relu(x + self.net(x))


class ResnetGenerator(nn.Cell):
    def __init__(self, in_channels: int = 3, out_channels: int = 3, residual_blocks: int = 4):
        super().__init__()
        self.encoder = nn.SequentialCell(
            GenConv(in_channels, 64),
            GenConv(64, 128, 2),
            GenConv(128, 256, 2),
        )
        self.body = nn.SequentialCell(*[ResidualConvBlock(256) for _ in range(residual_blocks)])
        self.decoder = nn.SequentialCell(
            mint.nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            mint.nn.ReLU(),
            mint.nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            mint.nn.ReLU(),
            mint.nn.Conv2d(64, out_channels, kernel_size=7, padding=3, bias=True),
            nn.Tanh(),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.decoder(self.body(self.encoder(x)))


class PatchDiscriminator(nn.Cell):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2),
            GenConv(64, 128, 2),
            GenConv(128, 256, 2),
            mint.nn.Conv2d(256, 1, kernel_size=3, padding=1, bias=True),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x)


class StarGenerator(nn.Cell):
    def __init__(self, image_channels: int = 3, domains: int = 5):
        super().__init__()
        self.net = ResnetGenerator(image_channels + domains, image_channels, residual_blocks=3)

    def construct(self, image: Tensor, labels: Tensor) -> Tensor:
        batch, _, height, width = image.shape
        labels = labels.reshape((batch, labels.shape[1], 1, 1))
        labels = mint.tile(labels, (1, 1, height, width))
        return self.net(mint.cat((image, labels), dim=1))


class CycleGanBenchmark(BenchmarkCase):
    name = "pytorch_CycleGAN_and_pix2pix"
    default_mode = "train"
    default_batch_size = 1

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.gen_ab = ResnetGenerator()
        self.gen_ba = ResnetGenerator()
        self.disc_a = PatchDiscriminator()
        self.disc_b = PatchDiscriminator()
        self.real_a = Tensor(rng.standard_normal((self.batch_size, 3, 128, 128)), ms.float32)
        self.real_b = Tensor(rng.standard_normal((self.batch_size, 3, 128, 128)), ms.float32)
        self.model = self.gen_ab
        self.inputs = (self.real_a,)
        if self.mode == "train":
            params = []
            for model in (self.gen_ab, self.gen_ba, self.disc_a, self.disc_b):
                params.extend(model.trainable_params())
            self.params = ParameterTuple(params)
            self.loss_scale = Tensor(1.0 / (self.batch_size * 3 * 128 * 128), ms.float32)

            def forward_fn(real_a, real_b):
                fake_b = self.gen_ab(real_a)
                rec_a = self.gen_ba(fake_b)
                fake_a = self.gen_ba(real_b)
                rec_b = self.gen_ab(fake_a)
                pred_a = self.disc_a(fake_a)
                pred_b = self.disc_b(fake_b)
                cycle = mint.sum((rec_a - real_a) * (rec_a - real_a) + (rec_b - real_b) * (rec_b - real_b))
                adv = mint.sum(pred_a * pred_a) + mint.sum(pred_b * pred_b)
                return cycle * self.loss_scale + adv * Tensor(1e-4, ms.float32)

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.gen_ab.set_train(False)
        return self.gen_ab(self.real_a)

    def train_step(self):
        for model in (self.gen_ab, self.gen_ba, self.disc_a, self.disc_b):
            model.set_train(True)
        loss, _ = self.grad_fn(self.real_a, self.real_b)
        return loss


class StarGanBenchmark(BenchmarkCase):
    name = "pytorch_stargan"
    default_mode = "train"
    default_batch_size = 2

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.generator = StarGenerator()
        self.discriminator = PatchDiscriminator(3)
        self.image = Tensor(rng.standard_normal((self.batch_size, 3, 128, 128)), ms.float32)
        self.labels = Tensor(rng.integers(0, 2, size=(self.batch_size, 5)).astype(np.float32), ms.float32)
        self.model = self.generator
        self.inputs = (self.image, self.labels)
        if self.mode == "train":
            self.params = ParameterTuple(self.generator.trainable_params() + self.discriminator.trainable_params())
            self.loss_scale = Tensor(1.0 / (self.batch_size * 3 * 128 * 128), ms.float32)

            def forward_fn(image, labels):
                fake = self.generator(image, labels)
                pred = self.discriminator(fake)
                rec = self.generator(fake, labels)
                return mint.sum((rec - image) * (rec - image)) * self.loss_scale + mint.sum(pred * pred) * Tensor(1e-4, ms.float32)

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.generator.set_train(False)
        return self.generator(self.image, self.labels)

    def train_step(self):
        self.generator.set_train(True)
        self.discriminator.set_train(True)
        loss, _ = self.grad_fn(self.image, self.labels)
        return loss
