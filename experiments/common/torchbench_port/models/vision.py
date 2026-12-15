from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Parameter, ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase
from .attention import TransformerEncoderBlock


def _global_avg_pool2d(x: Tensor) -> Tensor:
    return mint.mean(x, dim=(2, 3), keepdim=True)


class AlexNet(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.features = nn.SequentialCell(
            mint.nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(),
            mint.nn.MaxPool2d(kernel_size=3, stride=2),
            mint.nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(),
            mint.nn.MaxPool2d(kernel_size=3, stride=2),
            mint.nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(),
            mint.nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            mint.nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            mint.nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.flatten = nn.Flatten()
        self.classifier = nn.SequentialCell(
            mint.nn.Linear(256 * 6 * 6, 4096),
            mint.nn.ReLU(),
            mint.nn.Linear(4096, 4096),
            mint.nn.ReLU(),
            mint.nn.Linear(4096, num_classes),
        )

    def construct(self, x: Tensor) -> Tensor:
        x = self.features(x)
        return self.classifier(self.flatten(x))


class DenseLayer(nn.Cell):
    def __init__(self, in_channels: int, growth_rate: int):
        super().__init__()
        self.layers = nn.SequentialCell(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            mint.nn.Conv2d(in_channels, growth_rate * 4, kernel_size=1),
            nn.BatchNorm2d(growth_rate * 4),
            nn.ReLU(),
            mint.nn.Conv2d(growth_rate * 4, growth_rate, kernel_size=3, padding=1),
        )

    def construct(self, x: Tensor) -> Tensor:
        return mint.cat((x, self.layers(x)), dim=1)


class DenseBlock(nn.Cell):
    def __init__(self, layers: int, in_channels: int, growth_rate: int):
        super().__init__()
        cells = []
        channels = in_channels
        for _ in range(layers):
            cells.append(DenseLayer(channels, growth_rate))
            channels += growth_rate
        self.block = nn.SequentialCell(*cells)
        self.out_channels = channels

    def construct(self, x: Tensor) -> Tensor:
        return self.block(x)


class Transition(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.SequentialCell(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            mint.nn.Conv2d(in_channels, out_channels, kernel_size=1),
            mint.nn.AvgPool2d(kernel_size=2, stride=2),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.layers(x)


class DenseNet121(nn.Cell):
    def __init__(self, num_classes: int = 1000, growth_rate: int = 32):
        super().__init__()
        channels = 64
        cells = [
            mint.nn.Conv2d(3, channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        ]
        for i, block_layers in enumerate((6, 12, 24, 16)):
            block = DenseBlock(block_layers, channels, growth_rate)
            cells.append(block)
            channels = block.out_channels
            if i != 3:
                out_channels = channels // 2
                cells.append(Transition(channels, out_channels))
                channels = out_channels
        cells.extend([nn.BatchNorm2d(channels), nn.ReLU()])
        self.features = nn.SequentialCell(*cells)
        self.flatten = nn.Flatten()
        self.classifier = mint.nn.Linear(channels, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = mint_nn.adaptive_avg_pool2d(x, (1, 1))
        return self.classifier(self.flatten(x))


class ConvBnAct(nn.Cell):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        activation: str | None = "relu",
    ):
        super().__init__()
        padding = kernel_size // 2
        cells: list[nn.Cell] = [
            mint.nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation == "relu":
            cells.append(mint.nn.ReLU())
        elif activation == "hswish":
            cells.append(mint.nn.Hardswish())
        elif activation == "silu":
            cells.append(mint.nn.SiLU())
        self.net = nn.SequentialCell(*cells)

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x)


class BasicBlock(nn.Cell):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBnAct(in_channels, channels, stride=stride)
        self.conv2 = ConvBnAct(channels, channels, activation=None)
        self.relu = mint.nn.ReLU()
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.SequentialCell(
                mint.nn.Conv2d(in_channels, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def construct(self, x: Tensor) -> Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        return self.relu(self.conv2(self.conv1(x)) + identity)


class Bottleneck(nn.Cell):
    expansion = 4

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: int = 1,
        groups: int = 1,
        width_per_group: int = 64,
    ):
        super().__init__()
        width = int(channels * (width_per_group / 64.0)) * groups
        out_channels = channels * self.expansion
        self.conv1 = ConvBnAct(in_channels, width, kernel_size=1)
        self.conv2 = ConvBnAct(width, width, stride=stride, groups=groups)
        self.conv3 = ConvBnAct(width, out_channels, kernel_size=1, activation=None)
        self.relu = mint.nn.ReLU()
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.SequentialCell(
                mint.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def construct(self, x: Tensor) -> Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        return self.relu(self.conv3(self.conv2(self.conv1(x))) + identity)


class ResNet(nn.Cell):
    def __init__(
        self,
        block: type[BasicBlock] | type[Bottleneck],
        layers: tuple[int, int, int, int],
        num_classes: int = 1000,
        groups: int = 1,
        width_per_group: int = 64,
    ):
        super().__init__()
        self.in_channels = 64
        self.groups = groups
        self.width_per_group = width_per_group
        self.stem = nn.SequentialCell(
            mint.nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            mint.nn.ReLU(),
            mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.flatten = mint.nn.Flatten()
        self.fc = mint.nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(
        self,
        block: type[BasicBlock] | type[Bottleneck],
        channels: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.SequentialCell:
        cells = [
            block(
                self.in_channels,
                channels,
                stride=stride,
                groups=self.groups,
                width_per_group=self.width_per_group,
            )
            if block is Bottleneck
            else block(self.in_channels, channels, stride=stride)
        ]
        self.in_channels = channels * block.expansion
        for _ in range(1, blocks):
            if block is Bottleneck:
                cells.append(block(self.in_channels, channels, groups=self.groups, width_per_group=self.width_per_group))
            else:
                cells.append(block(self.in_channels, channels))
        return nn.SequentialCell(*cells)

    def construct(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = _global_avg_pool2d(x)
        return self.fc(self.flatten(x))


class InvertedResidual(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int, activation: str = "relu"):
        super().__init__()
        hidden = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels
        cells: list[nn.Cell] = []
        if expand_ratio != 1:
            cells.append(ConvBnAct(in_channels, hidden, kernel_size=1, activation=activation))
        cells.extend(
            [
                ConvBnAct(hidden, hidden, stride=stride, groups=hidden, activation=activation),
                mint.nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.net = nn.SequentialCell(*cells)

    def construct(self, x: Tensor) -> Tensor:
        out = self.net(x)
        return x + out if self.use_residual else out


class MobileNetV2(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        cells: list[nn.Cell] = [ConvBnAct(3, 32, stride=2)]
        in_channels = 32
        for expand, channels, repeats, stride in (
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ):
            for i in range(repeats):
                cells.append(InvertedResidual(in_channels, channels, stride if i == 0 else 1, expand))
                in_channels = channels
        cells.append(ConvBnAct(in_channels, 1280, kernel_size=1))
        self.features = nn.SequentialCell(*cells)
        self.flatten = mint.nn.Flatten()
        self.classifier = mint.nn.Linear(1280, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = _global_avg_pool2d(self.features(x))
        return self.classifier(self.flatten(x))


class MobileNetV3Large(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        cells: list[nn.Cell] = [ConvBnAct(3, 16, stride=2, activation="hswish")]
        in_channels = 16
        for expand, channels, repeats, stride, activation in (
            (1, 16, 1, 1, "relu"),
            (4, 24, 2, 2, "relu"),
            (3, 40, 3, 2, "relu"),
            (3, 80, 4, 2, "hswish"),
            (6, 112, 2, 1, "hswish"),
            (6, 160, 3, 2, "hswish"),
        ):
            for i in range(repeats):
                cells.append(InvertedResidual(in_channels, channels, stride if i == 0 else 1, expand, activation))
                in_channels = channels
        cells.extend([ConvBnAct(in_channels, 960, kernel_size=1, activation="hswish")])
        self.features = nn.SequentialCell(*cells)
        self.head = nn.SequentialCell(
            mint.nn.Linear(960, 1280),
            mint.nn.Hardswish(),
            mint.nn.Dropout(p=0.2),
            mint.nn.Linear(1280, num_classes),
        )
        self.flatten = mint.nn.Flatten()

    def construct(self, x: Tensor) -> Tensor:
        x = _global_avg_pool2d(self.features(x))
        return self.head(self.flatten(x))


class MnasNet(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        cells: list[nn.Cell] = [
            ConvBnAct(3, 32, stride=2),
            ConvBnAct(32, 32, stride=1, groups=32),
            ConvBnAct(32, 16, kernel_size=1),
        ]
        in_channels = 16
        for expand, channels, repeats, stride in (
            (3, 24, 3, 2),
            (3, 40, 3, 2),
            (6, 80, 3, 2),
            (6, 96, 2, 1),
            (6, 192, 4, 2),
            (6, 320, 1, 1),
        ):
            for i in range(repeats):
                cells.append(InvertedResidual(in_channels, channels, stride if i == 0 else 1, expand))
                in_channels = channels
        cells.append(ConvBnAct(in_channels, 1280, kernel_size=1))
        self.features = nn.SequentialCell(*cells)
        self.flatten = mint.nn.Flatten()
        self.classifier = mint.nn.Linear(1280, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = _global_avg_pool2d(self.features(x))
        return self.classifier(self.flatten(x))


class Fire(nn.Cell):
    def __init__(self, in_channels: int, squeeze_channels: int, expand1x1: int, expand3x3: int):
        super().__init__()
        self.squeeze = ConvBnAct(in_channels, squeeze_channels, kernel_size=1)
        self.expand1x1 = ConvBnAct(squeeze_channels, expand1x1, kernel_size=1)
        self.expand3x3 = ConvBnAct(squeeze_channels, expand3x3, kernel_size=3)

    def construct(self, x: Tensor) -> Tensor:
        x = self.squeeze(x)
        return mint.cat((self.expand1x1(x), self.expand3x3(x)), dim=1)


class SqueezeNet11(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.features = nn.SequentialCell(
            ConvBnAct(3, 64, kernel_size=3, stride=2),
            mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Fire(64, 16, 64, 64),
            Fire(128, 16, 64, 64),
            mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Fire(128, 32, 128, 128),
            Fire(256, 32, 128, 128),
            mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Fire(256, 48, 192, 192),
            Fire(384, 48, 192, 192),
            Fire(384, 64, 256, 256),
            Fire(512, 64, 256, 256),
        )
        self.classifier = nn.SequentialCell(
            mint.nn.Dropout(p=0.5),
            mint.nn.Conv2d(512, num_classes, kernel_size=1, bias=True),
            mint.nn.ReLU(),
        )
        self.flatten = mint.nn.Flatten()

    def construct(self, x: Tensor) -> Tensor:
        x = self.classifier(self.features(x))
        x = _global_avg_pool2d(x)
        return self.flatten(x)


class ChannelShuffle(nn.Cell):
    def __init__(self, groups: int):
        super().__init__()
        self.groups = groups

    def construct(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        x = x.reshape((batch, self.groups, channels // self.groups, height, width))
        x = x.transpose((0, 2, 1, 3, 4))
        return x.reshape((batch, channels, height, width))


class ShuffleUnit(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.stride = stride
        branch_channels = out_channels // 2
        if stride > 1:
            self.branch1 = nn.SequentialCell(
                ConvBnAct(in_channels, in_channels, stride=stride, groups=in_channels, activation=None),
                ConvBnAct(in_channels, branch_channels, kernel_size=1),
            )
            in_branch = in_channels
        else:
            self.branch1 = None
            in_branch = branch_channels
        self.branch2 = nn.SequentialCell(
            ConvBnAct(in_branch, branch_channels, kernel_size=1),
            ConvBnAct(branch_channels, branch_channels, stride=stride, groups=branch_channels, activation=None),
            ConvBnAct(branch_channels, branch_channels, kernel_size=1),
        )
        self.shuffle = ChannelShuffle(2)

    def construct(self, x: Tensor) -> Tensor:
        if self.stride == 1:
            channels = x.shape[1] // 2
            x1 = x[:, :channels, :, :]
            x2 = x[:, channels:, :, :]
            out = mint.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = mint.cat((self.branch1(x), self.branch2(x)), dim=1)
        return self.shuffle(out)


class ShuffleNetV2X10(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.stem = nn.SequentialCell(
            ConvBnAct(3, 24, stride=2),
            mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stage2 = self._make_stage(24, 116, 4)
        self.stage3 = self._make_stage(116, 232, 8)
        self.stage4 = self._make_stage(232, 464, 4)
        self.conv5 = ConvBnAct(464, 1024, kernel_size=1)
        self.flatten = mint.nn.Flatten()
        self.fc = mint.nn.Linear(1024, num_classes)

    def _make_stage(self, in_channels: int, out_channels: int, repeats: int) -> nn.SequentialCell:
        cells = [ShuffleUnit(in_channels, out_channels, stride=2)]
        for _ in range(1, repeats):
            cells.append(ShuffleUnit(out_channels, out_channels, stride=1))
        return nn.SequentialCell(*cells)

    def construct(self, x: Tensor) -> Tensor:
        x = self.conv5(self.stage4(self.stage3(self.stage2(self.stem(x)))))
        x = _global_avg_pool2d(x)
        return self.fc(self.flatten(x))


class VisionTransformer(nn.Cell):
    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        hidden: int = 192,
        depth: int = 4,
        heads: int = 3,
        num_classes: int = 1000,
    ):
        super().__init__()
        patches = (image_size // patch_size) ** 2
        self.patch_embed = mint.nn.Conv2d(3, hidden, kernel_size=patch_size, stride=patch_size, padding=0)
        self.pos_embed = Parameter(Tensor(np.zeros((1, patches, hidden), dtype=np.float32)), name="pos_embed")
        self.blocks = nn.SequentialCell(*[TransformerEncoderBlock(hidden, heads, hidden * 4) for _ in range(depth)])
        self.norm = nn.LayerNorm((hidden,))
        self.head = mint.nn.Linear(hidden, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = self.patch_embed(x)
        batch, hidden, height, width = x.shape
        x = x.reshape((batch, hidden, height * width)).transpose((0, 2, 1))
        x = self.blocks(x + self.pos_embed)
        x = self.norm(mint.mean(x, dim=1))
        return self.head(x)


class SqueezeExcite(nn.Cell):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = mint.nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.act = mint.nn.SiLU()
        self.fc2 = mint.nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def construct(self, x: Tensor) -> Tensor:
        scale = _global_avg_pool2d(x)
        scale = mint.sigmoid(self.fc2(self.act(self.fc1(scale))))
        return x * scale


class EfficientNetBlock(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int = 4):
        super().__init__()
        hidden = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels
        self.net = nn.SequentialCell(
            ConvBnAct(in_channels, hidden, kernel_size=1, activation="silu"),
            ConvBnAct(hidden, hidden, stride=stride, groups=hidden, activation="silu"),
            SqueezeExcite(hidden),
            mint.nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def construct(self, x: Tensor) -> Tensor:
        out = self.net(x)
        return x + out if self.use_residual else out


class TimmEfficientNet(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        cells: list[nn.Cell] = [ConvBnAct(3, 32, stride=2, activation="silu")]
        in_channels = 32
        for channels, repeats, stride, expand in (
            (16, 1, 1, 1),
            (24, 2, 2, 4),
            (40, 2, 2, 4),
            (80, 3, 2, 4),
            (112, 3, 1, 4),
            (192, 4, 2, 4),
            (320, 1, 1, 4),
        ):
            for i in range(repeats):
                cells.append(EfficientNetBlock(in_channels, channels, stride if i == 0 else 1, expand))
                in_channels = channels
        cells.append(ConvBnAct(in_channels, 1280, kernel_size=1, activation="silu"))
        self.features = nn.SequentialCell(*cells)
        self.flatten = mint.nn.Flatten()
        self.head = mint.nn.Linear(1280, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = _global_avg_pool2d(self.features(x))
        return self.head(self.flatten(x))


class NfBlock(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        mid = out_channels // 2
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(in_channels, mid, kernel_size=1, bias=True),
            mint.nn.SiLU(),
            mint.nn.Conv2d(mid, mid, kernel_size=3, stride=stride, padding=1, groups=max(1, mid // 16), bias=True),
            mint.nn.SiLU(),
            mint.nn.Conv2d(mid, out_channels, kernel_size=1, bias=True),
        )
        self.skip = None
        if stride != 1 or in_channels != out_channels:
            self.skip = mint.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True)
        self.out_act = mint.nn.SiLU()

    def construct(self, x: Tensor) -> Tensor:
        identity = x if self.skip is None else self.skip(x)
        return self.out_act(identity + self.net(x) * 0.2)


class TimmNfNet(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.stem = nn.SequentialCell(
            mint.nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=True),
            mint.nn.SiLU(),
            mint.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=True),
            mint.nn.SiLU(),
        )
        self.body = nn.SequentialCell(
            NfBlock(64, 128, 2),
            NfBlock(128, 128),
            NfBlock(128, 256, 2),
            NfBlock(256, 256),
            NfBlock(256, 512, 2),
            NfBlock(512, 512),
        )
        self.flatten = mint.nn.Flatten()
        self.head = mint.nn.Linear(512, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = _global_avg_pool2d(self.body(self.stem(x)))
        return self.head(self.flatten(x))


class TimmRegNet(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.stem = ConvBnAct(3, 32, stride=2)
        self.stage1 = self._make_stage(32, 64, 2, 2)
        self.stage2 = self._make_stage(64, 160, 3, 2)
        self.stage3 = self._make_stage(160, 384, 4, 2)
        self.stage4 = self._make_stage(384, 768, 2, 2)
        self.flatten = mint.nn.Flatten()
        self.head = mint.nn.Linear(768, num_classes)

    def _make_stage(self, in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.SequentialCell:
        cells = [Bottleneck(in_channels, out_channels // Bottleneck.expansion, stride=stride, groups=8, width_per_group=16)]
        for _ in range(1, blocks):
            cells.append(Bottleneck(out_channels, out_channels // Bottleneck.expansion, groups=8, width_per_group=16))
        return nn.SequentialCell(*cells)

    def construct(self, x: Tensor) -> Tensor:
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        x = _global_avg_pool2d(x)
        return self.head(self.flatten(x))


class SplitAttentionBlock(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, radix: int = 2):
        super().__init__()
        self.radix = radix
        self.out_channels = out_channels
        self.conv = ConvBnAct(in_channels, out_channels * radix, stride=stride, groups=radix)
        self.attn = nn.SequentialCell(
            mint.nn.Conv2d(out_channels, max(32, out_channels // 4), kernel_size=1, bias=True),
            mint.nn.ReLU(),
            mint.nn.Conv2d(max(32, out_channels // 4), out_channels * radix, kernel_size=1, bias=True),
        )
        self.skip = None
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.SequentialCell(
                mint.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = mint.nn.ReLU()

    def construct(self, x: Tensor) -> Tensor:
        feat = self.conv(x)
        batch, _, height, width = feat.shape
        splits = feat.reshape((batch, self.radix, self.out_channels, height, width))
        fused = mint.sum(splits, dim=1)
        weights = self.attn(_global_avg_pool2d(fused)).reshape((batch, self.radix, self.out_channels, 1, 1))
        weights = mint.softmax(weights, dim=1)
        out = mint.sum(splits * weights, dim=1)
        identity = x if self.skip is None else self.skip(x)
        return self.relu(out + identity)


class TimmResNeSt(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.stem = nn.SequentialCell(
            ConvBnAct(3, 64, stride=2),
            mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.body = nn.SequentialCell(
            SplitAttentionBlock(64, 128, 2),
            SplitAttentionBlock(128, 128),
            SplitAttentionBlock(128, 256, 2),
            SplitAttentionBlock(256, 256),
            SplitAttentionBlock(256, 512, 2),
            SplitAttentionBlock(512, 512),
        )
        self.flatten = mint.nn.Flatten()
        self.head = mint.nn.Linear(512, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = _global_avg_pool2d(self.body(self.stem(x)))
        return self.head(self.flatten(x))


class OsaBlock(nn.Cell):
    def __init__(self, in_channels: int, inner_channels: int, out_channels: int, layers: int = 4):
        super().__init__()
        self.layers = nn.CellList()
        channels = in_channels
        for _ in range(layers):
            self.layers.append(ConvBnAct(channels, inner_channels))
            channels = inner_channels
        self.concat_conv = ConvBnAct(in_channels + inner_channels * layers, out_channels, kernel_size=1)

    def construct(self, x: Tensor) -> Tensor:
        outputs = [x]
        y = x
        for layer in self.layers:
            y = layer(y)
            outputs.append(y)
        return self.concat_conv(mint.cat(tuple(outputs), dim=1))


class TimmVoVNet(nn.Cell):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.stem = nn.SequentialCell(
            ConvBnAct(3, 64, stride=2),
            ConvBnAct(64, 64),
            ConvBnAct(64, 128, stride=2),
        )
        self.stage1 = OsaBlock(128, 64, 256)
        self.pool1 = mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage2 = OsaBlock(256, 80, 384)
        self.pool2 = mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage3 = OsaBlock(384, 96, 512)
        self.pool3 = mint.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage4 = OsaBlock(512, 112, 768)
        self.flatten = mint.nn.Flatten()
        self.head = mint.nn.Linear(768, num_classes)

    def construct(self, x: Tensor) -> Tensor:
        x = self.stage1(self.stem(x))
        x = self.stage2(self.pool1(x))
        x = self.stage3(self.pool2(x))
        x = self.stage4(self.pool3(x))
        x = _global_avg_pool2d(x)
        return self.head(self.flatten(x))


class _VisionBenchmark(BenchmarkCase):
    image_size = 224

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.inputs = Tensor(
            rng.standard_normal((self.batch_size, 3, self.image_size, self.image_size)),
            ms.float32,
        )
        if self.mode == "train":
            self.labels = Tensor(rng.integers(0, 1000, size=(self.batch_size,)), ms.int32)
            self.loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
            self.learning_rate = 0.01
            self.params = ParameterTuple(self.model.trainable_params())

            def forward_fn(x, y):
                return self.loss(self.model(x), y)

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.inputs)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.inputs, self.labels)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss


class AlexNetBenchmark(_VisionBenchmark):
    name = "alexnet"
    default_mode = "infer"
    default_batch_size = 2

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = AlexNet()
        super().__init__(mode, batch_size)


class DenseNet121Benchmark(_VisionBenchmark):
    name = "densenet121"
    default_mode = "infer"
    default_batch_size = 64

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = DenseNet121()
        super().__init__(mode, batch_size)


class ResNet18Benchmark(_VisionBenchmark):
    name = "resnet18"
    default_mode = "infer"
    default_batch_size = 4

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = ResNet(BasicBlock, (2, 2, 2, 2))
        super().__init__(mode, batch_size)


class ResNet50Benchmark(_VisionBenchmark):
    name = "resnet50"
    default_mode = "infer"
    default_batch_size = 4

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = ResNet(Bottleneck, (3, 4, 6, 3))
        super().__init__(mode, batch_size)


class ResNet152Benchmark(_VisionBenchmark):
    name = "resnet152"
    default_mode = "infer"
    default_batch_size = 2

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = ResNet(Bottleneck, (3, 8, 36, 3))
        super().__init__(mode, batch_size)


class ResNext5032x4dBenchmark(_VisionBenchmark):
    name = "resnext50_32x4d"
    default_mode = "infer"
    default_batch_size = 2

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = ResNet(Bottleneck, (3, 4, 6, 3), groups=32, width_per_group=4)
        super().__init__(mode, batch_size)


class MobileNetV2Benchmark(_VisionBenchmark):
    name = "mobilenet_v2"
    default_mode = "infer"
    default_batch_size = 8

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = MobileNetV2()
        super().__init__(mode, batch_size)


class MobileNetV3LargeBenchmark(_VisionBenchmark):
    name = "mobilenet_v3_large"
    default_mode = "infer"
    default_batch_size = 8

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = MobileNetV3Large()
        super().__init__(mode, batch_size)


class MnasNet10Benchmark(_VisionBenchmark):
    name = "mnasnet1_0"
    default_mode = "infer"
    default_batch_size = 8

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = MnasNet()
        super().__init__(mode, batch_size)


class SqueezeNet11Benchmark(_VisionBenchmark):
    name = "squeezenet1_1"
    default_mode = "infer"
    default_batch_size = 8

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = SqueezeNet11()
        super().__init__(mode, batch_size)


class ShuffleNetV2X10Benchmark(_VisionBenchmark):
    name = "shufflenet_v2_x1_0"
    default_mode = "infer"
    default_batch_size = 8

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = ShuffleNetV2X10()
        super().__init__(mode, batch_size)


class TimmVisionTransformerBenchmark(_VisionBenchmark):
    name = "timm_vision_transformer"
    default_mode = "infer"
    default_batch_size = 4

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = VisionTransformer()
        super().__init__(mode, batch_size)


class TimmEfficientNetBenchmark(_VisionBenchmark):
    name = "timm_efficientnet"
    default_mode = "infer"
    default_batch_size = 4

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = TimmEfficientNet()
        super().__init__(mode, batch_size)


class TimmNfNetBenchmark(_VisionBenchmark):
    name = "timm_nfnet"
    default_mode = "infer"
    default_batch_size = 2

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = TimmNfNet()
        super().__init__(mode, batch_size)


class TimmRegNetBenchmark(_VisionBenchmark):
    name = "timm_regnet"
    default_mode = "infer"
    default_batch_size = 4

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = TimmRegNet()
        super().__init__(mode, batch_size)


class TimmResNeStBenchmark(_VisionBenchmark):
    name = "timm_resnest"
    default_mode = "infer"
    default_batch_size = 4

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = TimmResNeSt()
        super().__init__(mode, batch_size)


class TimmVoVNetBenchmark(_VisionBenchmark):
    name = "timm_vovnet"
    default_mode = "infer"
    default_batch_size = 4

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        self.model = TimmVoVNet()
        super().__init__(mode, batch_size)
