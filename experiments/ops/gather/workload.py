DEFAULT_SIZE = 1024
OP_NAME = "gather"


def shape_desc(size):
    return f"input=[{size},16], index=[{size},16], dim=0"


def create_op(size):
    import mindspore.mint as mint

    return lambda x, index: mint.gather(x, 0, index)


def make_inputs(size, seed):
    import numpy as np
    import mindspore as ms

    rng = np.random.default_rng(seed + size)
    x = rng.standard_normal((size, 16)).astype(np.float32)
    index = np.arange(size - 1, -1, -1, dtype=np.int32).reshape(size, 1)
    index = np.broadcast_to(index, (size, 16)).copy()
    return ms.Tensor(x), ms.Tensor(index)
