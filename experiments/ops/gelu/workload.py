DEFAULT_SIZE = 1024
OP_NAME = "gelu"


def shape_desc(size):
    return f"x=[{size}]"


def create_op(size):
    import mindspore.mint.nn.functional as mint_nn

    return lambda x: mint_nn.gelu(x)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    return (ms.Tensor(rng.standard_normal(size).astype(np.float32)),)
