#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

os.environ.pop("RANK_TABLE_FILE", None)

import mindspore as ms
from mindspore.common import dtype as mstype
from mindspore.common.initializer import TruncatedNormal, initializer
from mindspore.train.serialization import save_checkpoint, load_checkpoint, load_param_into_net

import mindspore.dataset as ds
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms

from mindspore import mint, jit
from mindspore.mint import nn as mnn

import mindspore.nn as nn

PROF_OUT_DIR = "/home/ma-user/work/pp/cnns/googlenet/capture_mode/baseline/profiler_output"
CKPT_DIR = "/home/ma-user/work/pp/cnns/googlenet/capture_mode/ast/checkpoints"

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

def weight_init():
    return TruncatedNormal(0.02)

def _init_param(param, init_obj):
    param.set_data(initializer(init_obj, param.shape, param.dtype))

def conv2d_mint(in_ch, out_ch, k, s=1, p=0, dtype=None, bias=False):
    layer = mnn.Conv2d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=k,
        stride=s,
        padding=p,
        bias=bias,
        dtype=dtype,
    )
    _init_param(layer.weight, weight_init())
    if bias and hasattr(layer, "bias") and layer.bias is not None:
        _init_param(layer.bias, weight_init())
    return layer

def linear_mint(in_f, out_f, dtype=None, bias=True):
    layer = mnn.Linear(in_features=in_f, out_features=out_f, bias=bias, dtype=dtype)
    _init_param(layer.weight, weight_init())
    if bias and layer.bias is not None:
        _init_param(layer.bias, weight_init())
    return layer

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

def create_dataset_cifar10(bin_dir, training=True):
    device_num, rank_id = _get_rank_info()

    if device_num == 1:
        dset = ds.Cifar10Dataset(bin_dir, shuffle=training)
    else:
        dset = ds.Cifar10Dataset(
            bin_dir,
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

class Conv2dBlock(mnn.Cell):
    def __init__(self, in_ch, out_ch, k=1, s=1, same=True, dtype=None):
        super().__init__()
        p = (k // 2) if same else 0
        self.conv = conv2d_mint(in_ch, out_ch, k, s=s, p=p, dtype=dtype, bias=False)

        if hasattr(mnn, "BatchNorm2d"):
            self.bn = mnn.BatchNorm2d(out_ch, eps=0.001, momentum=0.99)
        else:
            self.bn = nn.BatchNorm2d(out_ch, eps=0.001, momentum=0.99)

        self.relu = mnn.ReLU()

    def construct(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Inception(mnn.Cell):
    def __init__(self, in_ch, n1x1, n3x3red, n3x3, n5x5red, n5x5, pool_planes, dtype=None):
        super().__init__()
        self.b1 = Conv2dBlock(in_ch, n1x1, k=1, s=1, same=True, dtype=dtype)
        self.b2 = nn.SequentialCell([
            Conv2dBlock(in_ch, n3x3red, k=1, s=1, same=True, dtype=dtype),
            Conv2dBlock(n3x3red, n3x3, k=3, s=1, same=True, dtype=dtype),
        ])
        self.b3 = nn.SequentialCell([
            Conv2dBlock(in_ch, n5x5red, k=1, s=1, same=True, dtype=dtype),
            Conv2dBlock(n5x5red, n5x5, k=3, s=1, same=True, dtype=dtype),
        ])
        self.pool = mnn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.b4 = Conv2dBlock(in_ch, pool_planes, k=1, s=1, same=True, dtype=dtype)

    def construct(self, x):
        b1 = self.b1(x)
        b2 = self.b2(x)
        b3 = self.b3(x)
        b4 = self.b4(self.pool(x))
        return mint.cat((b1, b2, b3, b4), dim=1)

class GoogleNet(mnn.Cell):
    def __init__(self, num_classes, include_top=True, dtype=None):
        super().__init__()
        self.conv1 = Conv2dBlock(3, 64, k=7, s=2, same=True, dtype=dtype)
        self.maxpool1 = mnn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.conv2 = Conv2dBlock(64, 64, k=1, s=1, same=True, dtype=dtype)
        self.conv3 = Conv2dBlock(64, 192, k=3, s=1, same=True, dtype=dtype)
        self.maxpool2 = mnn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.block3a = Inception(192, 64, 96, 128, 16, 32, 32, dtype=dtype)
        self.block3b = Inception(256, 128, 128, 192, 32, 96, 64, dtype=dtype)
        self.maxpool3 = mnn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.block4a = Inception(480, 192, 96, 208, 16, 48, 64, dtype=dtype)
        self.block4b = Inception(512, 160, 112, 224, 24, 64, 64, dtype=dtype)
        self.block4c = Inception(512, 128, 128, 256, 24, 64, 64, dtype=dtype)
        self.block4d = Inception(512, 112, 144, 288, 32, 64, 64, dtype=dtype)
        self.block4e = Inception(528, 256, 160, 320, 32, 128, 128, dtype=dtype)
        self.maxpool4 = mnn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.block5a = Inception(832, 256, 160, 320, 32, 128, 128, dtype=dtype)
        self.block5b = Inception(832, 384, 192, 384, 48, 128, 128, dtype=dtype)

        self.include_top = include_top
        self.dropout = mnn.Dropout(p=0.2)

        if include_top:
            self.flatten = mnn.Flatten()
            self.classifier = linear_mint(1024, num_classes, dtype=dtype, bias=True)

    def _impl(self, x):
        x = self.conv1(x)
        x = self.maxpool1(x)

        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)

        x = self.block3a(x)
        x = self.block3b(x)
        x = self.maxpool3(x)

        x = self.block4a(x)
        x = self.block4b(x)
        x = self.block4c(x)
        x = self.block4d(x)
        x = self.block4e(x)
        x = self.maxpool4(x)

        x = self.block5a(x)
        x = self.block5b(x)

        if not self.include_top:
            return x

        x = mint.mean(x, dim=(2, 3), keepdim=True)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def construct(self, x):
        return self._impl(x)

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

    print("\n=== Run profiler (GoogleNet-mint) ===")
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

    net = GoogleNet(num_classes=num_classes, include_top=True, dtype=DTYPE)
    net.set_train(True)

    optimizer = mint.optim.SGD(net.trainable_params(), lr=LR, momentum=MOMENTUM)

    steps = run_train_with_profiler(net, optimizer, train_ds)

    ckpt = os.path.join(CKPT_DIR, f"googlenet_{DATASET_NAME}_ast.ckpt")
    save_checkpoint(net, ckpt)
    print(f"[OK] checkpoint saved: {ckpt} (steps={steps})")

if __name__ == "__main__":
    main()
