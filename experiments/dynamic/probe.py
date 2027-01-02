"""Isolated Ascend pilot. One new process per case, variant and capture mode."""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", choices=["biogpt", "rope", "bart_guard", "bart-base", "bart-large-cnn", "t5-base", "t5-small"])
parser.add_argument("variant", choices=["original", "rewrite", "logs", "guard", "both"])
parser.add_argument("mode", choices=["eager", "ast", "bytecode", "trace"])
parser.add_argument("--level", choices=["O0", "O1"], default="O0")
parser.add_argument("--strict", action="store_true")
parser.add_argument("--device", type=int, default=0)
parser.add_argument("--reverse", action="store_true")
parser.add_argument("--axes", action="store_true", help="BioGPT only: explicit transpose permutations")
parser.add_argument("--restore-fp32", action="store_true", help="BART only: restore PyNative output type after JIT")
parser.add_argument("--cycles", type=int, default=10)
parser.add_argument("--precompute", action="store_true", help="LongRoPE rewrite: precompute frequency vectors")
args = parser.parse_args()
if args.precompute and (args.case, args.variant) != ("rope", "rewrite"):
    parser.error("--precompute applies only to rope rewrite")
if args.restore_fp32 and not args.case.startswith("bart-"):
    parser.error("--restore-fp32 applies only to BART")
if args.axes and args.case != "biogpt":
    parser.error("--axes applies only to biogpt")
if args.reverse and args.case.startswith(("bart-", "t5-")):
    parser.error("--reverse requires a multi-input replay")
if args.cycles < 1 or (args.strict and args.mode not in ("ast", "bytecode")):
    parser.error("cycles must be positive and fullgraph requires ast or bytecode")
out = HERE / "runs" / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" +
                       "_".join([args.case, args.variant, args.mode]))
out.mkdir(parents=True)
print(out, flush=True)
os.chdir(out)
import numpy as np
import mindspore as ms
from mindspore import nn, ops
from workloads import prepare

random.seed(0)
np.random.seed(0)
ms.set_seed(0)
ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=args.device)
meta = dict(**vars(args), ms=ms.__version__, module=ms.__file__)
Path("settings.json").write_text(json.dumps(meta, indent=2))


class ExplicitMask(nn.Cell):
    def __init__(self, model):
        super().__init__(auto_prefix=False)
        self.model = model

    def construct(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          use_cache=False, return_dict=False)[0]


def biogpt():
    original, (ids, mask), _, _ = prepare("huggingface/biogpt", 0, None)
    # This MindOne implementation materializes an all-ones mask for None.
    fixed = ExplicitMask(original.__self__.model)
    fixed.set_train(False)
    interior = mask.asnumpy().copy()
    interior[0, 256] = 0
    return original, fixed.construct, {
        "A": (ids, ops.ones_like(mask)), "B": (ids, mask),
        "C": (ids, ms.Tensor(interior))}


def arrays(result):
    values = result if isinstance(result, (list, tuple)) else (result,)
    return [v.asnumpy().copy() for v in values]


def main():
    from mechanisms import bart_guard, rope
    reference, rewrite, inputs = {"biogpt": biogpt, "bart_guard": bart_guard, "rope": lambda: rope(args.precompute)}[args.case]()
    expected = {key: arrays(reference(*sample)) for key, sample in inputs.items()}
    if args.axes:
        from mechanisms import explicit_axes
        explicit_axes()
    forward = reference if args.variant == "original" else rewrite
    run = forward if args.mode == "eager" else ms.jit(
        forward, capture_mode=args.mode, jit_level=args.level, fullgraph=args.strict,
        dynamic=0, backend="ms_backend")
    keys = list(inputs)
    if args.reverse:
        keys.reverse()
    # Exercise transitions and same-path replays before isolated mixed timing.
    schedule = keys + keys[::-1] + keys
    ms.runtime.synchronize()
    with open("checks.jsonl", "w") as f:
        for key in schedule:
            actual = arrays(run(*inputs[key]))
            target = expected[key]
            assert len(actual) == len(target)
            for x, y in zip(actual, target):
                assert x.shape == y.shape and x.dtype == y.dtype
                if args.case != "bart_guard":
                    assert np.isfinite(x).all() and np.isfinite(y).all()
            exact = all(np.array_equal(x, y, equal_nan=True) for x, y in zip(actual, target))
            error = max(float(np.max(np.abs(x[np.isfinite(y)].astype(float) -
                                              y[np.isfinite(y)].astype(float))))
                        for x, y in zip(actual, target))
            print(json.dumps(dict(key=key, exact=exact, max_abs=error if np.isfinite(error) else str(error))), file=f, flush=True)
            for x, y in zip(actual, target):
                np.testing.assert_allclose(x, y, atol=1e-4, rtol=1e-4, equal_nan=True)
    ms.runtime.synchronize()
    rows = []
    for key in keys * args.cycles:
        start = time.perf_counter_ns()
        result = run(*inputs[key])
        ms.runtime.synchronize()
        rows.append((key, (time.perf_counter_ns() - start) / 1e6))
    Path("times.csv").write_text("key,ms\n" + "".join(f"{k},{t}\n" for k,t in rows))
    print("PASS", args.case, args.variant, args.mode, np.median([t for k,t in rows]))


if __name__ == "__main__":
    if args.case.startswith(("bart-", "t5-")):
        from ablate import ablate
        if args.variant == "rewrite" or (args.case.startswith("t5") and args.variant in ("guard", "both")):
            parser.error("use original/logs for T5, original/logs/guard/both for BART")
        ablate(args)
    else:
        if args.variant not in ("original", "rewrite"):
            parser.error("use original/rewrite")
        main()
