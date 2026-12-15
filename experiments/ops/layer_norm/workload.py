DEFAULT_SIZE = 1024
OP_NAME = "layer_norm"


def shape_desc(size):
    return f"x=[32,{size}], normalized_shape=[{size}]"


def create_op(size):
    import mindspore.mint.nn.functional as mint_nn

    return lambda x: mint_nn.layer_norm(x, (size,))


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    return (ms.Tensor(rng.standard_normal((32, size)).astype(np.float32)),)
