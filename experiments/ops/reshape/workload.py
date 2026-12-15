DEFAULT_SIZE = 1024
OP_NAME = "reshape"


def shape_desc(size):
    return f"x=[{size},16] -> [16,{size}]"


def create_op(size):
    import mindspore.mint as mint

    return lambda x: mint.reshape(x, (16, size))


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    return (ms.Tensor(rng.standard_normal((size, 16)).astype(np.float32)),)
