"""Complete TIMM workloads from benchmarks/dynamo."""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Parameter, ParameterTuple, Tensor, nn

from common.torchbench_port.common import BenchmarkCase
from common.torchbench_port.models.attention import MultiHeadAttention, TransformerEncoderBlock


class DeiTBlock(nn.Cell):
    def __init__(self, hidden=192, heads=3):
        super().__init__()
        self.norm1 = nn.LayerNorm((hidden,))
        self.attn = MultiHeadAttention(hidden, heads)
        self.norm2 = nn.LayerNorm((hidden,))
        self.mlp = nn.SequentialCell(
            mint.nn.Linear(hidden, hidden * 4), nn.GELU(),
            mint.nn.Linear(hidden * 4, hidden),
        )

    def construct(self, x):
        normed = self.norm1(x)
        x = x + self.attn(normed, normed)
        return x + self.mlp(self.norm2(x))


class DistilledDeiT(nn.Cell):
    """Distilled DeiT, patch16, 224px, 1000 classes."""
    def __init__(self, embed=192, heads=3, depth=12):
        super().__init__()
        patches = 14 * 14
        self.embed = embed
        self.patch_embed = mint.nn.Conv2d(3, embed, 16, stride=16)
        self.cls_token = Parameter(Tensor(np.zeros((1, 1, embed), np.float32)), name="cls_token")
        self.dist_token = Parameter(Tensor(np.zeros((1, 1, embed), np.float32)), name="dist_token")
        self.pos_embed = Parameter(Tensor(np.zeros((1, patches + 2, embed), np.float32)), name="pos_embed")
        self.blocks = nn.SequentialCell(*[
            DeiTBlock(embed, heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm((embed,))
        self.head = mint.nn.Linear(embed, 1000)
        self.head_dist = mint.nn.Linear(embed, 1000)

    def construct(self, x):
        x = self.patch_embed(x)
        batch = x.shape[0]
        x = x.reshape((batch, self.embed, -1)).transpose((0, 2, 1))
        cls = mint.tile(self.cls_token, (batch, 1, 1))
        dist = mint.tile(self.dist_token, (batch, 1, 1))
        x = self.norm(self.blocks(mint.cat((cls, dist, x), dim=1) + self.pos_embed))
        return (self.head(x[:, 0]) + self.head_dist(x[:, 1])) * 0.5


# 兼容此前直接导入的内部类名。
DeiTTiny = DistilledDeiT


class ConvBn(nn.Cell):
    def __init__(self, in_channels, out_channels, kernel, stride=1, padding=0):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                           padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
        )
    def construct(self, x):
        return self.net(x)


class RepVggBlock(nn.Cell):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.branch3 = ConvBn(in_channels, out_channels, 3, stride, 1)
        self.branch1 = ConvBn(in_channels, out_channels, 1, stride)
        self.identity = nn.BatchNorm2d(in_channels) if stride == 1 and in_channels == out_channels else None
        self.relu = nn.ReLU()

    def construct(self, x):
        out = self.branch3(x) + self.branch1(x)
        if self.identity is not None:
            out = out + self.identity(x)
        return self.relu(out)


class RepVggA2(nn.Cell):
    """TIMM RepVGG-A2 training-time multi-branch topology."""
    def __init__(self):
        super().__init__()
        self.stage0 = RepVggBlock(3, 48, stride=2)
        channels = (48, 96, 192, 1280)
        counts = (2, 4, 14, 1)
        stages, in_channels = [], 48
        for out_channels, count in zip(channels, counts):
            blocks = [RepVggBlock(in_channels, out_channels, stride=2)]
            blocks.extend(RepVggBlock(out_channels, out_channels) for _ in range(1, count))
            stages.append(nn.SequentialCell(*blocks))
            in_channels = out_channels
        self.stage1, self.stage2, self.stage3, self.stage4 = stages
        self.flatten = mint.nn.Flatten()
        self.head = mint.nn.Linear(1280, 1000)

    def construct(self, x):
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stage0(x)))))
        x = mint_nn.adaptive_avg_pool2d(x, (1, 1))
        return self.head(self.flatten(x))


class _TimmBenchmark(BenchmarkCase):
    default_mode, default_batch_size = "infer", 128

    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.inputs = Tensor(rng.standard_normal((self.batch_size, 3, 224, 224)), ms.float32)
        if self.mode == "train":
            self.labels = Tensor(rng.integers(0, 1000, self.batch_size), ms.int32)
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


class DeiTTinyBenchmark(_TimmBenchmark):
    name = "deit_tiny_patch16_224.fb_in1k"
    def __init__(self, mode=None, batch_size=None):
        self.model = DistilledDeiT()
        super().__init__(mode, batch_size)


class DeiTBaseDistilledBenchmark(_TimmBenchmark):
    name = "deit_base_distilled_patch16_224"
    def __init__(self, mode=None, batch_size=None):
        self.model = DistilledDeiT(embed=768, heads=12, depth=12)
        super().__init__(mode, batch_size)


class MobileNetV2Benchmark(_TimmBenchmark):
    name = "mobilenetv2_100"
    def __init__(self, mode=None, batch_size=None):
        from common.torchbench_port.models.vision import MobileNetV2
        self.model = MobileNetV2()
        super().__init__(mode, batch_size)


class RepVggA2Benchmark(_TimmBenchmark):
    name = "repvgg_a2"
    def __init__(self, mode=None, batch_size=None):
        self.model = RepVggA2()
        super().__init__(mode, batch_size)
