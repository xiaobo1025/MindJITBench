"""Complete TorchBench workloads selected for graph-capture coverage."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Parameter, ParameterTuple, Tensor, nn, ops

from common.torchbench_port.common import BenchmarkCase


def _group_norm(channels):
    return nn.GroupNorm(min(channels, 32), channels)


class GroupNormBasicBlock(nn.Cell):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = mint.nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = _group_norm(channels)
        self.conv2 = mint.nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = _group_norm(channels)
        self.relu = nn.ReLU()
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.SequentialCell(
                mint.nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                _group_norm(channels),
            )

    def construct(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.norm1(self.conv1(x)))
        return self.relu(self.norm2(self.conv2(x)) + identity)


class GroupNormResNet18(nn.Cell):
    """TorchVision ResNet-18 with the GroupNorm replacement used by DP workloads."""
    def __init__(self, num_classes):
        super().__init__()
        self.in_channels = 64
        self.stem = nn.SequentialCell(
            mint.nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            _group_norm(64), nn.ReLU(), mint.nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.flatten = mint.nn.Flatten()
        self.fc = mint.nn.Linear(512, num_classes)

    def _make_layer(self, channels, count, stride=1):
        cells = [GroupNormBasicBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        cells.extend(GroupNormBasicBlock(channels, channels) for _ in range(1, count))
        return nn.SequentialCell(*cells)

    def construct(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        x = mint_nn.adaptive_avg_pool2d(x, (1, 1))
        return self.fc(self.flatten(x))


class _DpCifarBenchmark(BenchmarkCase):
    default_mode, default_batch_size = "infer", 64
    num_classes = 10

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = GroupNormResNet18(self.num_classes)
        self.inputs = Tensor(rng.standard_normal((self.batch_size, 3, 32, 32)), ms.float32)
        if self.mode == "train":
            self.labels = Tensor(rng.integers(0, self.num_classes, self.batch_size), ms.int32)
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


class FunctorchDpCifar10Benchmark(_DpCifarBenchmark):
    name, num_classes = "functorch_dp_cifar10", 1000


class OpacusCifar10Benchmark(_DpCifarBenchmark):
    name, num_classes = "opacus_cifar10", 10


class GcnLayer(nn.Cell):
    def __init__(self, channels):
        super().__init__()
        self.linear = mint.nn.Linear(channels, channels, bias=False)
        self.bias = Parameter(Tensor(np.zeros((channels,), np.float32)), name="bias")

    def construct(self, x, source, target, norm, num_nodes):
        x = self.linear(x)
        messages = ops.gather(x, source, 0) * norm.reshape((-1, 1))
        return ops.unsorted_segment_sum(messages, target, num_nodes) + self.bias


class BasicGcn(nn.Cell):
    """Three-layer 64-channel PyG BasicGNN GCN topology."""
    def __init__(self, channels=64, num_layers=3):
        super().__init__()
        self.layers = nn.CellList([GcnLayer(channels) for _ in range(num_layers)])
        self.relu = nn.ReLU()

    def construct(self, x, edge_index):
        num_nodes = x.shape[0]
        loops = mint.arange(num_nodes, dtype=ms.int32)
        source = mint.cat((edge_index[0], loops), dim=0)
        target = mint.cat((edge_index[1], loops), dim=0)
        ones = mint.ones((target.shape[0],), dtype=x.dtype)
        degree = ops.unsorted_segment_sum(ones, target, num_nodes)
        inv_sqrt = ops.rsqrt(ops.maximum(degree, Tensor(1.0, x.dtype)))
        norm = ops.gather(inv_sqrt, source, 0) * ops.gather(inv_sqrt, target, 0)
        for index, layer in enumerate(self.layers):
            x = layer(x, source, target, norm, num_nodes)
            if index + 1 != len(self.layers):
                x = self.relu(x)
        return x


class BasicGnnGcnBenchmark(BenchmarkCase):
    name, default_mode, default_batch_size = "basic_gnn_gcn", "infer", 1

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = BasicGcn(64, 3)
        self.node_features = Tensor(rng.standard_normal((10_000, 64)), ms.float32)
        self.edge_index = Tensor(rng.integers(0, 10_000, (2, 200_000)), ms.int32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.grad_fn = ms.value_and_grad(
                lambda x, e: mint.mean(self.model(x, e) ** 2), None, self.params
            )

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.node_features, self.edge_index)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.node_features, self.edge_index)
        return loss


class PaintBasicBlock(nn.Cell):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = mint.nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = mint.nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut = None
        if stride != 1 or in_channels != channels:
            self.shortcut = nn.SequentialCell(
                mint.nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        self.relu = nn.ReLU()

    def construct(self, x):
        identity = x if self.shortcut is None else self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)) + identity)


class LearningToPaintActor(nn.Cell):
    """Exact ResNet-18 actor topology returned by TorchBench LearningToPaint."""
    def __init__(self, num_inputs=9, num_outputs=65):
        super().__init__()
        self.in_channels = 64
        self.conv1 = mint.nn.Conv2d(num_inputs, 64, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.layer1 = self._make_layer(64, 2, stride=2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.pool = mint.nn.AvgPool2d(4)
        self.flatten = mint.nn.Flatten()
        self.fc = mint.nn.Linear(512, num_outputs)

    def _make_layer(self, channels, count, stride):
        cells = [PaintBasicBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        cells.extend(PaintBasicBlock(channels, channels) for _ in range(1, count))
        return nn.SequentialCell(*cells)

    def construct(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return mint.sigmoid(self.fc(self.flatten(self.pool(x))))


class LearningToPaintBenchmark(BenchmarkCase):
    name, default_mode, default_batch_size = "LearningToPaint", "infer", 96

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = LearningToPaintActor(9, 65)
        self.inputs = Tensor(
            rng.standard_normal((self.batch_size, 9, 128, 128)), ms.float32
        )
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.grad_fn = ms.value_and_grad(
                lambda x: mint.mean(self.model(x) ** 2), None, self.params
            )

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, _ = self.grad_fn(self.inputs)
        return loss
