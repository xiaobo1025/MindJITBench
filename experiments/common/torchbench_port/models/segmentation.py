from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase


class DoubleConv(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            mint.nn.ReLU(),
            mint.nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            mint.nn.ReLU(),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x)


class DownsampleConv(nn.Cell):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            mint.nn.ReLU(),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x)


class UNet(nn.Cell):
    def __init__(self, in_channels: int = 3, out_channels: int = 21):
        super().__init__()
        self.down1 = DoubleConv(in_channels, 32)
        self.pool1 = DownsampleConv(32)
        self.down2 = DoubleConv(32, 64)
        self.pool2 = DownsampleConv(64)
        self.down3 = DoubleConv(64, 128)
        self.pool3 = DownsampleConv(128)
        self.bottleneck = DoubleConv(128, 256)
        self.up3 = mint.nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0, bias=False)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = mint.nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0, bias=False)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = mint.nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=False)
        self.dec1 = DoubleConv(64, 32)
        self.head = mint.nn.Conv2d(32, out_channels, kernel_size=1, bias=True)

    def construct(self, x: Tensor) -> Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        d3 = self.down3(self.pool2(d2))
        x = self.bottleneck(self.pool3(d3))
        x = self.dec3(mint.cat((self.up3(x), d3), dim=1))
        x = self.dec2(mint.cat((self.up2(x), d2), dim=1))
        x = self.dec1(mint.cat((self.up1(x), d1), dim=1))
        return self.head(x)


class PytorchUnetBenchmark(BenchmarkCase):
    name = "pytorch_unet"
    default_mode = "infer"
    default_batch_size = 2

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = UNet()
        self.inputs = Tensor(rng.standard_normal((self.batch_size, 3, 256, 256)), ms.float32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.loss_scale = Tensor(1.0 / (self.batch_size * 21 * 256 * 256), ms.float32)

            def forward_fn(x):
                logits = self.model(x)
                return mint.sum(logits * logits) * self.loss_scale

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.inputs)
        return loss
