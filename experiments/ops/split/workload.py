DEFAULT_SIZE = 1024
OP_NAME = "split"


def shape_desc(size):
    return f"x=[2,{size}], split_size=1, dim=0"


def create_op(size):
    import mindspore.mint as mint

    return lambda x: mint.split(x, 1, dim=0)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    return (ms.Tensor(rng.standard_normal((2, size)).astype(np.float32)),)
