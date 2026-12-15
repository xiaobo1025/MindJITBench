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

PROF_OUT_DIR = "/home/ma-user/work/pp/cnns/vgg/capture_mode/baseline/profiler_output"
CKPT_DIR = "/home/ma-user/work/pp/cnns/vgg/capture_mode/ast/checkpoints"

DEVICE_TARGET = "Ascend"
DTYPE = ms.float32

DATASET_NAME = "cifar10"  # "cifar10" or "imagenet"
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 1

MAX_TRAIN_STEPS = 10

LR = 0.01
MOMENTUM = 0.9

CIFAR10_BIN_DIR = "/home/ma-user/work/pp/cnns/dataset/cifar-10-batches-bin"
CIFAR_NUM_CLASSES = 10

IMAGENET_DIR = "/home/ma-user/work/pp/cnns/dataset/imagenet"
IMAGENET_NUM_CLASSES = 1000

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

# =========================
# Dataset
# =========================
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

def weight_init():
    return TruncatedNormal(0.02)

def _init_param(param, init_obj):
    param.set_data(initializer(init_obj, param.shape, param.dtype))

def conv3x3(in_ch, out_ch, bias=True, dtype=None):
    layer = mnn.Conv2d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=bias,
        dtype=dtype,
    )
    _init_param(layer.weight, weight_init())
    if bias and getattr(layer, "bias", None) is not None:
        _init_param(layer.bias, weight_init())
    return layer

def linear(in_f, out_f, bias=True, dtype=None):
    layer = mnn.Linear(in_features=in_f, out_features=out_f, bias=bias, dtype=dtype)
    _init_param(layer.weight, weight_init())
    if bias and getattr(layer, "bias", None) is not None:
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

CFG = {
    "11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M",
           512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}

def make_layers(cfg_list, batch_norm=False, has_bias=True, dtype=None):
    layers = []
    in_ch = 3
    for v in cfg_list:
        if v == "M":
            layers.append(mnn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv = conv3x3(in_ch, v, bias=has_bias, dtype=dtype)
            if batch_norm:
                if hasattr(mnn, "BatchNorm2d"):
                    bn = mnn.BatchNorm2d(v, eps=1e-5, momentum=0.9)
                else:
                    bn = nn.BatchNorm2d(v, eps=1e-5, momentum=0.9)
                layers += [conv, bn, mnn.ReLU()]
            else:
                layers += [conv, mnn.ReLU()]
            in_ch = v
    return nn.SequentialCell(layers)

class VGG(mnn.Cell):
    def __init__(self, arch="16", num_classes=1000, batch_norm=False,
                 include_top=True, has_dropout=True, dtype=None, has_bias=True):
        super().__init__()
        self.features = make_layers(CFG[arch], batch_norm=batch_norm, has_bias=has_bias, dtype=dtype)
        self.include_top = include_top

        if include_top:
            self.flatten = mnn.Flatten()
            self.fc1 = linear(512 * 7 * 7, 4096, bias=True, dtype=dtype)
            self.fc2 = linear(4096, 4096, bias=True, dtype=dtype)
            self.fc3 = linear(4096, num_classes, bias=True, dtype=dtype)

            self.dropout = mnn.Dropout(p=0.5 if has_dropout else 0.0)
            self.relu = mnn.ReLU()

    def _impl(self, x):
        x = self.features(x)
        if not self.include_top:
            return x
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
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

    print("\n=== Run profiler (VGG16-mint) ===")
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

    # 可选：验证 ckpt 可加载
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

    net = VGG(
        arch="16",
        num_classes=num_classes,
        batch_norm=True,
        include_top=True,
        has_dropout=True,
        dtype=DTYPE,
        has_bias=True,
    )
    net.set_train(True)

    optimizer = mint.optim.SGD(net.trainable_params(), lr=LR, momentum=MOMENTUM)

    steps = run_train_with_profiler(net, optimizer, train_ds)

    ckpt = os.path.join(CKPT_DIR, f"vgg16_{DATASET_NAME}_ast.ckpt")
    save_checkpoint(net, ckpt)
    print(f"[OK] checkpoint saved: {ckpt} (steps={steps})")

if __name__ == "__main__":
    main()
