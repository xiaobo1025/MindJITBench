"""Additional complete TorchBench model ports for MindSpore 2.8 JIT studies."""

from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn

from common.torchbench_port.common import BenchmarkCase


class Vgg16(nn.Cell):
    """Complete TorchVision VGG-16 topology."""

    def __init__(self, num_classes: int = 1000):
        super().__init__()
        layout = (64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
                  512, 512, 512, "M", 512, 512, 512, "M")
        cells = []
        in_channels = 3
        for item in layout:
            if item == "M":
                cells.append(mint.nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                out_channels = int(item)
                cells.extend((mint.nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU()))
                in_channels = out_channels
        self.features = nn.SequentialCell(*cells)
        self.flatten = mint.nn.Flatten()
        self.classifier = nn.SequentialCell(
            mint.nn.Linear(512 * 7 * 7, 4096), nn.ReLU(),
            mint.nn.Linear(4096, 4096), nn.ReLU(),
            mint.nn.Linear(4096, num_classes),
        )

    def construct(self, x):
        return self.classifier(self.flatten(self.features(x)))


class Vgg16Benchmark(BenchmarkCase):
    name, default_mode, default_batch_size = "vgg16", "infer", 4

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = Vgg16()
        self.inputs = Tensor(rng.standard_normal((self.batch_size, 3, 224, 224)), ms.float32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.labels = Tensor(rng.integers(0, 1000, size=(self.batch_size,)), ms.int32)
            self.loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
            self.grad_fn = ms.value_and_grad(lambda x, y: self.loss(self.model(x), y), None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.inputs, self.labels)
        return loss


