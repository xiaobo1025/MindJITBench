DEFAULT_SIZE = 1024
OP_NAME = "softmax"


def shape_desc(size):
    return f"x=[32,{size}], dim=-1"


def create_op(size):
    import mindspore.mint as mint

    return lambda x: mint.softmax(x, dim=-1)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    return (ms.Tensor(rng.standard_normal((32, size)).astype(np.float32)),)
