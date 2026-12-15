DEFAULT_SIZE = 1024
OP_NAME = "conv2d"


def shape_desc(size):
    return f"x=[1,16,1,{size}], weight=[32,16,1,3]"


def create_op(size):
    import numpy as np
    import mindspore as ms
    import mindspore.mint.nn.functional as mint_nn

    rng = np.random.default_rng(2026 + size)
    weight = ms.Tensor(rng.standard_normal((32, 16, 1, 3)).astype(np.float32))
    return lambda x: mint_nn.conv2d(x, weight, bias=None, stride=1, padding=(0, 1), dilation=1, groups=1)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    return (ms.Tensor(rng.standard_normal((1, 16, 1, size)).astype(np.float32)),)
