DEFAULT_SIZE = 1024
OP_NAME = "nonzero"


def shape_desc(size):
    return f"x=[{size}]"


def create_op(size):
    import mindspore.mint as mint

    return lambda x: mint.nonzero(x)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    values = (np.arange(size) % 3 == 0).astype(np.int32)
    return (ms.Tensor(values),)
