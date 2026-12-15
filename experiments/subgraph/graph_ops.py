#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import Tensor


def randn_tensor(shape, rng, scale=0.02, dtype=np.float16):
    return Tensor((rng.standard_normal(shape) * scale).astype(dtype))


def bias_tensor(size, rng, scale=0.01, dtype=np.float16):
    return Tensor((rng.standard_normal((size,)) * scale).astype(dtype))


def int_tensor(shape, high, rng):
    return Tensor(rng.integers(0, high, size=shape, dtype=np.int32))


def linear(x, weight):
    return mint.matmul(x, weight)


def layer_norm(x, gamma, beta, eps=1e-5):
    return mint_nn.layer_norm(x, (x.shape[-1],), weight=gamma, bias=beta, eps=eps)


def conv2d(x, weight, bias, padding=None):
    pad = weight.shape[-1] // 2 if padding is None else int(padding)
    return mint_nn.conv2d(x, weight, bias, 1, pad, 1, 1)


def global_avg_2d(x):
    return mint.mean(mint.mean(x, dim=3), dim=2)


def global_max_2d(x):
    return mint.amax(mint.amax(x, dim=3), dim=2)


def expand_channel_weights(x):
    return mint.unsqueeze(mint.unsqueeze(x, -1), -1)

