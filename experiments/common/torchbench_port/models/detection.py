from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase


class ConvBlock(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.ReLU(),
        )

    def construct(self, x: Tensor) -> Tensor:
        return self.net(x)


class MaskRcnnLikeNet(nn.Cell):
    def __init__(self, num_classes: int = 80):
        super().__init__()
        self.backbone = nn.SequentialCell(
            ConvBlock(3, 32, 2),
            ConvBlock(32, 64, 2),
            ConvBlock(64, 128, 2),
            ConvBlock(128, 128, 2),
        )
        self.rpn = mint.nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.objectness = mint.nn.Conv2d(64, 9, kernel_size=1)
        self.box_delta = mint.nn.Conv2d(64, 36, kernel_size=1)
        self.fc = nn.SequentialCell(
            mint.nn.Linear(128 * 7 * 7, 1024),
            nn.ReLU(),
            mint.nn.Linear(1024, 1024),
            nn.ReLU(),
        )
        self.cls_score = mint.nn.Linear(1024, num_classes)
        self.bbox = mint.nn.Linear(1024, num_classes * 4)
        self.mask = nn.SequentialCell(
            mint.nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            mint.nn.ConvTranspose2d(128, 64, 4, 2, padding=1),
            nn.ReLU(),
            mint.nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def construct(self, image: Tensor):
        feat = self.backbone(image)
        rpn_feat = self.rpn(feat)
        pooled = mint_nn.adaptive_avg_pool2d(feat, (7, 7))
        head = self.fc(pooled.reshape((image.shape[0], -1)))
        return {
            "objectness": self.objectness(rpn_feat),
            "box_delta": self.box_delta(rpn_feat),
            "class_logits": self.cls_score(head),
            "boxes": self.bbox(head),
            "masks": self.mask(pooled),
        }


class EfficientDetLikeNet(nn.Cell):
    def __init__(self, num_classes: int = 90, anchors: int = 9):
        super().__init__()
        self.stem = nn.SequentialCell(
            ConvBlock(3, 32, 2),
            ConvBlock(32, 64, 2),
        )
        self.p3 = ConvBlock(64, 96, 2)
        self.p4 = ConvBlock(96, 96, 2)
        self.p5 = ConvBlock(96, 96, 2)
        self.fuse = ConvBlock(96, 96, 1)
        self.cls_head = nn.SequentialCell(
            ConvBlock(96, 96, 1),
            ConvBlock(96, 96, 1),
            mint.nn.Conv2d(96, anchors * num_classes, kernel_size=3, padding=1),
        )
        self.box_head = nn.SequentialCell(
            ConvBlock(96, 96, 1),
            ConvBlock(96, 96, 1),
            mint.nn.Conv2d(96, anchors * 4, kernel_size=3, padding=1),
        )

    def construct(self, image: Tensor):
        x = self.stem(image)
        p3 = self.p3(x)
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        p3 = mint_nn.adaptive_avg_pool2d(p3, (16, 16))
        p4 = mint_nn.adaptive_avg_pool2d(p4, (16, 16))
        p5 = mint_nn.adaptive_avg_pool2d(p5, (16, 16))
        fused = self.fuse(mint.mean(mint.stack((p3, p4, p5), dim=0), dim=0))
        return self.cls_head(fused), self.box_head(fused)


class VisionMaskRcnnBenchmark(BenchmarkCase):
    name = "vision_maskrcnn"
    default_mode = "infer"
    default_batch_size = 1

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = MaskRcnnLikeNet()
        self.image = Tensor(rng.standard_normal((self.batch_size, 3, 224, 224)), ms.float32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.learning_rate = 1e-3
            self.obj_target = Tensor(rng.standard_normal((self.batch_size, 9, 14, 14)), ms.float32)
            self.cls_target = Tensor(rng.integers(0, 80, size=(self.batch_size,)), ms.int32)

            def forward_fn(image):
                out = self.model(image)
                obj_loss = mint.mean((out["objectness"] - self.obj_target) ** 2)
                cls_loss = mint_nn.cross_entropy(out["class_logits"], self.cls_target)
                return obj_loss + cls_loss

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.image)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.image)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss


class TimmEfficientDetBenchmark(BenchmarkCase):
    name = "timm_efficientdet"
    default_mode = "train"
    default_batch_size = 1

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = EfficientDetLikeNet()
        self.image = Tensor(rng.standard_normal((self.batch_size, 3, 256, 256)), ms.float32)
        self.cls_target = Tensor(rng.standard_normal((self.batch_size, 810, 16, 16)), ms.float32)
        self.box_target = Tensor(rng.standard_normal((self.batch_size, 36, 16, 16)), ms.float32)
        self.learning_rate = 0.001
        self.params = ParameterTuple(self.model.trainable_params())

        def forward_fn(image, cls_target, box_target):
            cls_out, box_out = self.model(image)
            cls_diff = cls_out - cls_target
            box_diff = box_out - box_target
            return mint.mean(cls_diff * cls_diff) + mint.mean(box_diff * box_diff)

        self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.image)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.image, self.cls_target, self.box_target)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss
