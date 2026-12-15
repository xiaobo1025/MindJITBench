DEFAULT_SIZE = 1024
OP_NAME = "mul"


def shape_desc(size):
    return f"x=[{size}], y=[{size}]"


def create_op(size):
    import mindspore.mint as mint

    return lambda x, y: mint.mul(x, y)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    x = rng.standard_normal(size).astype(np.float32)
    y = rng.standard_normal(size).astype(np.float32)
    return ms.Tensor(x), ms.Tensor(y)
