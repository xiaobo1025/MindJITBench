DEFAULT_SIZE = 1024
OP_NAME = "concat"


def shape_desc(size):
    return f"x0=[{size}], x1=[{size}], dim=0"


def create_op(size):
    import mindspore.mint as mint

    return lambda x0, x1: mint.cat((x0, x1), dim=0)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    x0 = rng.standard_normal(size).astype(np.float32)
    x1 = rng.standard_normal(size).astype(np.float32)
    return ms.Tensor(x0), ms.Tensor(x1)
