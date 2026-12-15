DEFAULT_SIZE = 1024
OP_NAME = "batch_matmul"


def shape_desc(size):
    return f"a=[4,64,{size}], b=[4,{size},64]"


def create_op(size):
    import mindspore.mint as mint

    return lambda a, b: mint.bmm(a, b)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    a = rng.standard_normal((4, 64, size)).astype(np.float32)
    b = rng.standard_normal((4, size, 64)).astype(np.float32)
    return ms.Tensor(a), ms.Tensor(b)
