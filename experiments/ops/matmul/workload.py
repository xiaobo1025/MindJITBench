DEFAULT_SIZE = 1024
OP_NAME = "matmul"


def shape_desc(size):
    return f"a=[128,{size}], b=[{size},128]"


def create_op(size):
    import mindspore.mint as mint

    return lambda a, b: mint.matmul(a, b)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    a = rng.standard_normal((128, size)).astype(np.float32)
    b = rng.standard_normal((size, 128)).astype(np.float32)
    return ms.Tensor(a), ms.Tensor(b)
