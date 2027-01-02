"""Isolate Python indexing from LongRoPE. Run each variant in a fresh process."""
import argparse
import dis
import json
import platform

import mindspore as ms
import numpy as np


def indexed(freq):
    return freq[None, :, None]


def reshaped(freq):
    return freq.reshape((1, -1, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("indexed", "reshaped"))
    args = parser.parse_args()
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=0)
    func = indexed if args.variant == "indexed" else reshaped
    code = [i.opname for i in dis.get_instructions(func)]
    print(json.dumps(dict(python=platform.python_version(), ms=ms.__version__,
                          variant=args.variant, opcodes=code,
                          call_function="CALL_FUNCTION" in dis.opmap)), flush=True)
    run = ms.jit(func, capture_mode="bytecode", fullgraph=True, jit_level="O0",
                 dynamic=0, backend="ms_backend")
    for k in (1, 2):
        values = np.arange(48, dtype=np.float32) * k
        actual = run(ms.Tensor(values)).asnumpy()
        np.testing.assert_array_equal(actual, values[None, :, None])
    print("2/2 exact")


if __name__ == "__main__":
    main()
