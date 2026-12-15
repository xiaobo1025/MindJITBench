#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np

os.environ.pop("RANK_TABLE_FILE", None)

import mindspore as ms
from mindspore import Tensor
import mindspore.dataset as ds
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore.common import dtype as mstype
from mindspore.common.initializer import initializer
from mindspore.train.serialization import save_checkpoint, load_checkpoint, load_param_into_net

from mindspore import mint, jit
from mindspore.mint import nn as mnn

PROF_OUT_DIR = "/home/ma-user/work/pp/cnns/resnet50/capture_mode/baseline/profiler_output"
CKPT_DIR = "/home/ma-user/work/pp/cnns/resnet50/capture_mode/ast/checkpoints"

DEVICE_TARGET = "Ascend"
DTYPE = ms.float32

DATASET_NAME = "cifar10"  # "cifar10" or "imagenet"

CIFAR10_BIN_DIR = "/home/ma-user/work/pp/cnns/dataset/cifar-10-batches-bin"
CIFAR_NUM_CLASSES = 10

IMAGENET_DIR = "/home/ma-user/work/pp/cnns/dataset/imagenet"
IMAGENET_NUM_CLASSES = 1000

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 1

MAX_TRAIN_STEPS = 10

LR = 0.01
MOMENTUM = 0.9

PROFILE_ACTIVE_STEPS = 10

def ensure_dirs():
    os.makedirs(PROF_OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

def set_ms_context():
    ms.set_context(
        mode=ms.PYNATIVE_MODE,
        device_target=DEVICE_TARGET,
        pynative_synchronize=False,
    )

def _get_rank_info():
    rank_size = int(os.environ.get("RANK_SIZE", 1))
    if rank_size > 1:
        from mindspore.communication.management import get_rank, get_group_size
        return get_group_size(), get_rank()
    return 1, 0

def create_dataset_cifar10(data_dir, training=True):
    device_num, rank_id = _get_rank_info()

    if device_num == 1:
        dset = ds.Cifar10Dataset(data_dir, shuffle=training)
    else:
        dset = ds.Cifar10Dataset(
            data_dir,
            shuffle=training,
            num_shards=device_num,
            shard_id=rank_id,
        )

    trans_img = []
    if training:
        trans_img += [
            vision.RandomCrop((32, 32), padding=(4, 4, 4, 4)),
            vision.RandomHorizontalFlip(prob=0.5),
        ]
    trans_img += [
        vision.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        vision.Rescale(1.0 / 255.0, 0.0),
        vision.Normalize(mean=(0.4914, 0.4822, 0.4465),
                         std=(0.2023, 0.1994, 0.2010)),
        vision.HWC2CHW(),
    ]

    dset = dset.map(operations=trans_img, input_columns=["image"])
    dset = dset.map(operations=transforms.TypeCast(mstype.int32), input_columns=["label"])
    dset = dset.batch(BATCH_SIZE, drop_remainder=True)
    return dset

def create_dataset_imagenet(root_dir, training=True):
    device_num, rank_id = _get_rank_info()
    split = "train" if training else "val"
    path = os.path.join(root_dir, split)

    if device_num == 1:
        dset = ds.ImageFolderDataset(path, shuffle=training)
    else:
        dset = ds.ImageFolderDataset(path, shuffle=training, num_shards=device_num, shard_id=rank_id)

    mean = [0.485 * 255, 0.456 * 255, 0.406 * 255]
    std = [0.229 * 255, 0.224 * 255, 0.225 * 255]

    if training:
        trans_img = [
            vision.RandomCropDecodeResize(IMAGE_SIZE, scale=(0.08, 1.0), ratio=(0.75, 1.333)),
            vision.RandomHorizontalFlip(prob=0.5),
            vision.Normalize(mean=mean, std=std),
            vision.HWC2CHW(),
        ]
    else:
        trans_img = [
            vision.Decode(),
            vision.Resize(256),
            vision.CenterCrop(IMAGE_SIZE),
            vision.Normalize(mean=mean, std=std),
            vision.HWC2CHW(),
        ]

    dset = dset.map(operations=trans_img, input_columns=["image"])
    dset = dset.map(operations=transforms.TypeCast(mstype.int32), input_columns=["label"])
    dset = dset.batch(BATCH_SIZE, drop_remainder=True)
    return dset

def _init_param(param, init_obj):
    if isinstance(init_obj, Tensor):
        param.set_data(init_obj.astype(param.dtype))
    else:
        param.set_data(initializer(init_obj, param.shape, param.dtype))

def conv3x3(in_ch, out_ch, stride=1, dtype=None):
    layer = mnn.Conv2d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
        dtype=dtype,
    )
    _init_param(layer.weight, "XavierUniform")
    return layer

def conv1x1(in_ch, out_ch, stride=1, dtype=None):
    layer = mnn.Conv2d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=1,
        stride=stride,
        padding=0,
        bias=False,
        dtype=dtype,
    )
    _init_param(layer.weight, "XavierUniform")
    return layer

def conv7x7(in_ch, out_ch, stride=1, dtype=None):
    layer = mnn.Conv2d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=7,
        stride=stride,
        padding=3,
        bias=False,
        dtype=dtype,
    )
    _init_param(layer.weight, "XavierUniform")
    return layer

def bn_with_initialize(out_ch, dtype=None):
    bn = mnn.BatchNorm2d(
        num_features=out_ch,
        momentum=0.99,
        eps=1e-5,
        dtype=dtype,
    )
    if hasattr(bn, "moving_mean"):
        _init_param(bn.moving_mean, Tensor(np.zeros((out_ch,), np.float32)))
    if hasattr(bn, "moving_variance"):
        _init_param(bn.moving_variance, Tensor(np.ones((out_ch,), np.float32)))
    if hasattr(bn, "beta"):
        _init_param(bn.beta, Tensor(np.zeros((out_ch,), np.float32)))
    if hasattr(bn, "gamma"):
        _init_param(bn.gamma, "Uniform")
    return bn

def linear(in_f, out_f, bias=True, dtype=None):
    layer = mnn.Linear(in_features=in_f, out_features=out_f, bias=bias, dtype=dtype)
    _init_param(layer.weight, "XavierUniform")
    if bias and getattr(layer, "bias", None) is not None:
        _init_param(layer.bias, "Uniform")
    return layer

class ResidualBlock(mnn.Cell):
    expansion = 4

    def __init__(self, in_ch, out_ch, stride=1, dtype=None):
        super().__init__()
        mid_ch = out_ch // self.expansion

        self.conv1 = conv1x1(in_ch, mid_ch, stride=stride, dtype=dtype)
        self.bn1 = bn_with_initialize(mid_ch, dtype=dtype)
        self.conv2 = conv3x3(mid_ch, mid_ch, stride=1, dtype=dtype)
        self.bn2 = bn_with_initialize(mid_ch, dtype=dtype)
        self.conv3 = conv1x1(mid_ch, out_ch, stride=1, dtype=dtype)
        self.bn3 = bn_with_initialize(out_ch, dtype=dtype)
        self.relu = mnn.ReLU()

    def construct(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)

        out = out + identity
        out = self.relu(out)
        return out

class ResidualBlockWithDown(mnn.Cell):
    expansion = 4

    def __init__(self, in_ch, out_ch, stride=1, dtype=None):
        super().__init__()
        mid_ch = out_ch // self.expansion

        self.conv1 = conv1x1(in_ch, mid_ch, stride=stride, dtype=dtype)
        self.bn1 = bn_with_initialize(mid_ch, dtype=dtype)
        self.conv2 = conv3x3(mid_ch, mid_ch, stride=1, dtype=dtype)
        self.bn2 = bn_with_initialize(mid_ch, dtype=dtype)
        self.conv3 = conv1x1(mid_ch, out_ch, stride=1, dtype=dtype)
        self.bn3 = bn_with_initialize(out_ch, dtype=dtype)

        self.conv_down = conv1x1(in_ch, out_ch, stride=stride, dtype=dtype)
        self.bn_down = bn_with_initialize(out_ch, dtype=dtype)
        self.relu = mnn.ReLU()

    def construct(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)

        identity = self.conv_down(identity)
        identity = self.bn_down(identity)

        out = out + identity
        out = self.relu(out)
        return out

class MakeLayer0(mnn.Cell):
    def __init__(self, block, in_ch, out_ch, stride, dtype=None):
        super().__init__()
        self.a = ResidualBlockWithDown(in_ch, out_ch, stride=1, dtype=dtype)
        self.b = block(out_ch, out_ch, stride=stride, dtype=dtype)
        self.c = block(out_ch, out_ch, stride=1, dtype=dtype)

    def construct(self, x):
        x = self.a(x)
        x = self.b(x)
        x = self.c(x)
        return x

class MakeLayer1(mnn.Cell):
    def __init__(self, block, in_ch, out_ch, stride, dtype=None):
        super().__init__()
        self.a = ResidualBlockWithDown(in_ch, out_ch, stride=stride, dtype=dtype)
        self.b = block(out_ch, out_ch, stride=1, dtype=dtype)
        self.c = block(out_ch, out_ch, stride=1, dtype=dtype)
        self.d = block(out_ch, out_ch, stride=1, dtype=dtype)

    def construct(self, x):
        x = self.a(x)
        x = self.b(x)
        x = self.c(x)
        x = self.d(x)
        return x

class MakeLayer2(mnn.Cell):
    def __init__(self, block, in_ch, out_ch, stride, dtype=None):
        super().__init__()
        self.a = ResidualBlockWithDown(in_ch, out_ch, stride=stride, dtype=dtype)
        self.b = block(out_ch, out_ch, stride=1, dtype=dtype)
        self.c = block(out_ch, out_ch, stride=1, dtype=dtype)
        self.d = block(out_ch, out_ch, stride=1, dtype=dtype)
        self.e = block(out_ch, out_ch, stride=1, dtype=dtype)
        self.f = block(out_ch, out_ch, stride=1, dtype=dtype)

    def construct(self, x):
        x = self.a(x)
        x = self.b(x)
        x = self.c(x)
        x = self.d(x)
        x = self.e(x)
        x = self.f(x)
        return x

class MakeLayer3(mnn.Cell):
    def __init__(self, block, in_ch, out_ch, stride, dtype=None):
        super().__init__()
        self.a = ResidualBlockWithDown(in_ch, out_ch, stride=stride, dtype=dtype)
        self.b = block(out_ch, out_ch, stride=1, dtype=dtype)
        self.c = block(out_ch, out_ch, stride=1, dtype=dtype)

    def construct(self, x):
        x = self.a(x)
        x = self.b(x)
        x = self.c(x)
        return x

class ResNet(mnn.Cell):
    def __init__(self, block, num_classes=10, dtype=None):
        super().__init__()
        self.conv1 = conv7x7(3, 64, stride=2, dtype=dtype)
        self.bn1 = bn_with_initialize(64, dtype=dtype)
        self.relu = mnn.ReLU()
        self.maxpool = mnn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = MakeLayer0(block, in_ch=64, out_ch=256, stride=1, dtype=dtype)
        self.layer2 = MakeLayer1(block, in_ch=256, out_ch=512, stride=2, dtype=dtype)
        self.layer3 = MakeLayer2(block, in_ch=512, out_ch=1024, stride=2, dtype=dtype)
        self.layer4 = MakeLayer3(block, in_ch=1024, out_ch=2048, stride=2, dtype=dtype)

        self.fc = linear(512 * block.expansion, num_classes, dtype=dtype)

    def _impl(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = mint.mean(x, dim=(2, 3))
        x = self.fc(x)
        return x

    def construct(self, x):
        return self._impl(x)

def resnet50(num_classes=10, dtype=None):
    return ResNet(ResidualBlock, num_classes=num_classes, dtype=dtype)

def topk_correct(logits, labels, k=1):
    if k == 1:
        pred = mint.argmax(logits, dim=1)
        correct = mint.sum((pred == labels).astype(ms.int32))
        return int(correct.asnumpy()), int(labels.shape[0])

    _, idx = mint.topk(logits, k, dim=1, largest=True, sorted=False)
    labels_ = mint.unsqueeze(labels, 1).astype(idx.dtype)
    match = (idx == labels_)
    hit = mint.sum(match.astype(ms.int32), dim=1) > 0
    correct = mint.sum(hit.astype(ms.int32))
    return int(correct.asnumpy()), int(labels.shape[0])

def run_train_with_profiler(net, optimizer, train_ds):
    experimental_config = ms.profiler._ExperimentalConfig(
        profiler_level=ms.profiler.ProfilerLevel.Level0,
    )

    def forward_fn(images, labels):
        logits = net(images)
        loss = mint.nn.functional.cross_entropy(logits, labels, reduction="mean")
        return loss, logits

    grad_fn = ms.value_and_grad(forward_fn, None, optimizer.parameters, has_aux=True)
    import mindspore.ops as ops

    #@jit(capture_mode="ast", backend="ms_backend", jit_level="O0")
    def train_step(images, labels):
        (loss, logits), grads = grad_fn(images, labels)
        loss = ops.depend(loss, optimizer(grads))
        return loss, logits

    print("\n=== Run profiler (ResNet50-mint) ===")
    global_step = 0

    with ms.profiler.profile(
        activities=[ms.profiler.ProfilerActivity.CPU, ms.profiler.ProfilerActivity.NPU],
        schedule=ms.profiler.schedule(
            wait=0, warmup=0, active=int(PROFILE_ACTIVE_STEPS), repeat=1, skip_first=0
        ),
        on_trace_ready=ms.profiler.tensorboard_trace_handler(PROF_OUT_DIR),
        record_shapes=False,
        with_stack=True,
        experimental_config=experimental_config,
    ) as prof:
        print("============== Starting Training ==============")

        for epoch in range(EPOCHS):
            tot_c1, tot_n = 0, 0

            it = train_ds.create_tuple_iterator(num_epochs=1, output_numpy=False)
            for images, labels in it:
                global_step += 1
                images = images.astype(DTYPE)
                labels = labels.astype(ms.int32)

                loss, logits = train_step(images, labels)
                c1, n = topk_correct(logits, labels, k=1)
                tot_c1 += c1
                tot_n += n

                prof.step()

                if global_step % 20 == 0:
                    print(f"epoch:{epoch+1} step:{global_step} "
                          f"loss:{float(loss.asnumpy()):.6f} top1:{tot_c1/max(1,tot_n):.4f}")

                if MAX_TRAIN_STEPS is not None and global_step >= MAX_TRAIN_STEPS:
                    break

            print(f"[Train] epoch {epoch+1} done, top1={tot_c1/max(1,tot_n):.4f}, steps={global_step}")
            if MAX_TRAIN_STEPS is not None and global_step >= MAX_TRAIN_STEPS:
                break

    print(f"[OK] Profiling traces written to: {PROF_OUT_DIR}")

    return global_step

def run_eval(net, ckpt_path, eval_ds):
    print("============== Starting Eval ==============")
    net.set_train(False)

    param_dict = load_checkpoint(ckpt_path)
    load_param_into_net(net, param_dict)

    tot_c1, tot_c5, tot_n = 0, 0, 0
    for images, labels in eval_ds.create_tuple_iterator(num_epochs=1, output_numpy=False):
        images = images.astype(DTYPE)
        labels = labels.astype(ms.int32)
        logits = net(images)

        c1, n = topk_correct(logits, labels, k=1)
        tot_c1 += c1
        tot_n += n

        if DATASET_NAME == "imagenet":
            c5, _ = topk_correct(logits, labels, k=5)
            tot_c5 += c5

    if DATASET_NAME == "imagenet":
        print(f"[Eval] Top1={tot_c1/max(1,tot_n):.6f} Top5={tot_c5/max(1,tot_n):.6f}")
    else:
        print(f"[Eval] Acc={tot_c1/max(1,tot_n):.6f}")

def main():
    ensure_dirs()
    set_ms_context()

    if DATASET_NAME == "cifar10":
        train_ds = create_dataset_cifar10(CIFAR10_BIN_DIR, training=True)
        eval_ds = create_dataset_cifar10(CIFAR10_BIN_DIR, training=False)
        num_classes = CIFAR_NUM_CLASSES
    elif DATASET_NAME == "imagenet":
        train_ds = create_dataset_imagenet(IMAGENET_DIR, training=True)
        eval_ds = create_dataset_imagenet(IMAGENET_DIR, training=False)
        num_classes = IMAGENET_NUM_CLASSES
    else:
        raise ValueError(f"Unsupported DATASET_NAME={DATASET_NAME}")

    net = resnet50(num_classes=num_classes, dtype=DTYPE)
    net.set_train(True)

    optimizer = mint.optim.SGD(net.trainable_params(), lr=LR, momentum=MOMENTUM)

    steps = run_train_with_profiler(net, optimizer, train_ds)

    ckpt = os.path.join(CKPT_DIR, f"resnet50_{DATASET_NAME}_ast.ckpt")
    save_checkpoint(net, ckpt)
    print(f"[OK] checkpoint saved: {ckpt} (steps={steps})")

if __name__ == "__main__":
    main()
