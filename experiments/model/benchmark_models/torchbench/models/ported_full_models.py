"""MindSpore ports of complete workloads from ``torchbenchmark/models``."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import ParameterTuple, Tensor, nn
from common.torchbench_port.common import BenchmarkCase


class PhlippeResNetBlock(nn.Cell):
    def __init__(self, in_channels, out_channels, subsample=False):
        super().__init__()
        stride = 2 if subsample else 1
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(),
            mint.nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.downsample = mint.nn.Conv2d(in_channels, out_channels, 1, stride=2) if subsample else None
        self.relu = nn.ReLU()

    def construct(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(self.net(x) + residual)


class PhlippeResNet(nn.Cell):
    """Complete CIFAR-10 ResNet used by TorchBench ``phlippe_resnet``."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.input_net = nn.SequentialCell(
            mint.nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU()
        )
        blocks, in_channels = [], 16
        for group, out_channels in enumerate((16, 32, 64)):
            for index in range(3):
                subsample = group > 0 and index == 0
                blocks.append(PhlippeResNetBlock(in_channels, out_channels, subsample))
                in_channels = out_channels
        self.blocks = nn.SequentialCell(*blocks)
        self.flatten = mint.nn.Flatten()
        self.output = mint.nn.Linear(64, num_classes)

    def construct(self, x):
        x = self.blocks(self.input_net(x))
        x = mint_nn.adaptive_avg_pool2d(x, (1, 1))
        return self.output(self.flatten(x))


class PhlippeDenseLayer(nn.Cell):
    def __init__(self, in_channels, bn_size, growth_rate):
        super().__init__()
        hidden = bn_size * growth_rate
        self.net = nn.SequentialCell(
            nn.BatchNorm2d(in_channels), nn.ReLU(),
            mint.nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(),
            mint.nn.Conv2d(hidden, growth_rate, 3, padding=1, bias=False),
        )

    def construct(self, x):
        return mint.cat((self.net(x), x), dim=1)


class PhlippeDenseBlock(nn.Cell):
    def __init__(self, in_channels, num_layers, bn_size, growth_rate):
        super().__init__()
        self.block = nn.SequentialCell(*[
            PhlippeDenseLayer(in_channels + index * growth_rate, bn_size, growth_rate)
            for index in range(num_layers)
        ])

    def construct(self, x):
        return self.block(x)


class PhlippeTransition(nn.Cell):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.SequentialCell(
            nn.BatchNorm2d(in_channels), nn.ReLU(),
            mint.nn.Conv2d(in_channels, out_channels, 1, bias=False),
            mint.nn.AvgPool2d(2, stride=2),
        )

    def construct(self, x):
        return self.net(x)


class PhlippeDenseNet(nn.Cell):
    """Complete CIFAR-10 DenseNet used by TorchBench ``phlippe_densenet``."""
    def __init__(self, num_classes=10, growth_rate=16, bn_size=2):
        super().__init__()
        channels = growth_rate * bn_size
        self.input_net = mint.nn.Conv2d(3, channels, 3, padding=1)
        blocks = []
        for block_index, num_layers in enumerate((6, 6, 6, 6)):
            blocks.append(PhlippeDenseBlock(channels, num_layers, bn_size, growth_rate))
            channels += num_layers * growth_rate
            if block_index != 3:
                blocks.append(PhlippeTransition(channels, channels // 2))
                channels //= 2
        self.blocks = nn.SequentialCell(*blocks)
        self.output_norm = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.flatten = mint.nn.Flatten()
        self.output = mint.nn.Linear(channels, num_classes)

    def construct(self, x):
        x = self.relu(self.output_norm(self.blocks(self.input_net(x))))
        x = mint_nn.adaptive_avg_pool2d(x, (1, 1))
        return self.output(self.flatten(x))


class LennardJonesMlp(nn.Cell):
    """Complete energy MLP returned by TorchBench ``lennard_jones.get_module``."""
    def __init__(self):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Linear(1, 16), nn.Tanh(), mint.nn.Linear(16, 16), nn.Tanh(),
            mint.nn.Linear(16, 16), nn.Tanh(), mint.nn.Linear(16, 16), nn.Tanh(),
            mint.nn.Linear(16, 1),
        )

    def construct(self, norms):
        return self.net(norms)


class _CifarClassificationBenchmark(BenchmarkCase):
    default_mode, default_batch_size = "infer", 128

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.inputs = Tensor(rng.standard_normal((self.batch_size, 3, 32, 32)), ms.float32)
        if self.mode == "train":
            self.labels = Tensor(rng.integers(0, 10, self.batch_size), ms.int32)
            self.loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
            self.params = ParameterTuple(self.model.trainable_params())
            self.grad_fn = ms.value_and_grad(lambda x, y: self.loss(self.model(x), y), None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.inputs, self.labels)
        return loss


class PhlippeResNetBenchmark(_CifarClassificationBenchmark):
    name = "phlippe_resnet"
    def __init__(self, mode=None, batch_size=None):
        self.model = PhlippeResNet()
        super().__init__(mode, batch_size)


class PhlippeDenseNetBenchmark(_CifarClassificationBenchmark):
    name = "phlippe_densenet"
    def __init__(self, mode=None, batch_size=None):
        self.model = PhlippeDenseNet()
        super().__init__(mode, batch_size)


class LennardJonesBenchmark(BenchmarkCase):
    name, default_mode, default_batch_size = "lennard_jones", "infer", 1000

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        self.model = LennardJonesMlp()
        self.inputs = mint.linspace(0.5, 1.0, self.batch_size).reshape((-1, 1))
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.grad_fn = ms.value_and_grad(lambda x: mint.mean(self.model(x) ** 2), None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.inputs)
        return loss
