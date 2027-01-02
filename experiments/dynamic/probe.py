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
SEQ = ("bart-base", "bart-large-cnn", "BartForConditionalGeneration",
       "t5-base", "t5-small", "T5ForConditionalGeneration")
parser.add_argument("case", choices=["biogpt", "rope", "bart_guard", "phi4", *SEQ])
parser.add_argument("variant", choices=["original", "rewrite", "logs", "guard", "both", "bias"])
parser.add_argument("mode", choices=["eager", "ast", "bytecode", "trace"])
parser.add_argument("--level", choices=["O0", "O1"], default="O0")
parser.add_argument("--strict", action="store_true")
parser.add_argument("--device", type=int, default=0)
parser.add_argument("--reverse", action="store_true")
parser.add_argument("--axes", action="store_true", help="BioGPT only: explicit transpose permutations")
parser.add_argument("--restore-fp32", action="store_true", help="BART only: restore PyNative output type after JIT")
parser.add_argument("--cycles", type=int, default=10)
parser.add_argument("--precompute", action="store_true", help="LongRoPE rewrite: precompute frequency vectors")
parser.add_argument("--verify-only", action="store_true", help="only check outputs, skip timing")
parser.add_argument("--inline", nargs="+", choices=("mindone", "replay"))
parser.add_argument("--slices", action="store_true")
parser.add_argument("--local-axes", action="store_true")
parser.add_argument("--fixed-output", action="store_true")
parser.add_argument("--mask-guard", action="store_true")
parser.add_argument("--required-mask", action="store_true")
parser.add_argument("--rope-reshape", action="store_true")
parser.add_argument("--phi-path", action="store_true", help="specialize Phi-4 no-cache inference")
parser.add_argument("--restore-if", action="store_true", help="Phi-4 negative control")
args = parser.parse_args()
if args.restore_if and not args.phi_path:
    parser.error("--restore-if requires --phi-path")
if args.phi_path and (not args.rope_reshape or args.case != "phi4"):
    parser.error("--phi-path requires phi4 rewrite --rope-reshape")
if args.rope_reshape and (args.variant != "rewrite" or not (args.case == "phi4" or (args.case == "rope" and args.precompute))):
    parser.error("--rope-reshape requires phi4 rewrite or rope rewrite --precompute")
if args.required_mask and (not args.axes or args.variant != "rewrite"):
    parser.error("--required-mask requires biogpt rewrite --axes")
if (args.mask_guard or args.fixed_output) and not args.slices:
    parser.error("BioGPT mask and output specializations require --slices")
if args.local_axes and (not args.axes or args.inline):
    parser.error("--local-axes requires --axes without --inline")
if args.slices and (args.case != "biogpt" or args.variant != "rewrite"):
    parser.error("--slices requires biogpt rewrite")
if args.inline and (args.case != "biogpt" or args.mode != "bytecode"):
    parser.error("--inline requires BioGPT Bytecode")
if args.verify_only:
    args.cycles = 1
if args.precompute and (args.case, args.variant) != ("rope", "rewrite"):
    parser.error("--precompute applies only to rope rewrite")
if args.restore_fp32 and args.case not in SEQ[:3]:
    parser.error("--restore-fp32 applies only to BART")
if args.axes and args.case != "biogpt":
    parser.error("--axes applies only to biogpt")
if args.reverse and args.case in SEQ:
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
    if args.case == "phi4":
        return [result[0].asnumpy().copy()]
    values = result if isinstance(result, (list, tuple)) else (result,)
    return [v.asnumpy().copy() for v in values]


def main():
    from mechanisms import bart_guard, rope
    if args.case == "phi4":
        reference, (ids, mask, pos), _, _ = prepare("huggingface/Phi-4-mini-instruct", 0, None)
        inputs = {k: (ids, mask, pos + offset) for k, offset in zip("ABC", (0, 3584, 3585))}
        rewrite = reference
    else:
        reference, rewrite, inputs = {"biogpt": biogpt, "bart_guard": bart_guard, "rope": lambda: rope(args.precompute, args.rope_reshape)}[args.case]()
    expected = {key: arrays(reference(*sample)) for key, sample in inputs.items()}
    if args.case == "phi4" and args.variant == "rewrite":
        # Patch the rotary cells only after collecting unmodified full-model logits.
        _, method, _ = rope(True, args.rope_reshape, args.restore_if)
        cells = [layer.self_attn.rotary_emb for layer in reference.__self__.model.layers]
        for cell in cells:
            assert type(cell) is type(method.__self__)
            cell.short_freq = method.__self__.short_freq
            cell.long_freq = method.__self__.long_freq
        type(cells[0]).construct = method.__func__
        if args.phi_path:
            from phi_repair import specialize
            specialize(reference.__self__, method.__func__)
    if args.local_axes:
        from bio_repair import local_axes
        local_axes()
    elif args.axes:
        from mechanisms import explicit_axes
        explicit_axes()
    if args.required_mask:
        from bio_repair import required_mask
        required_mask()
    if args.slices:
        from bio_repair import eliminate_slices
        eliminate_slices()
        if args.mask_guard:
            from bio_repair import mask_guard
            mask_guard()
        if args.fixed_output:
            from bio_repair import fixed_output
            fixed_output()
    forward = reference if args.variant == "original" else rewrite
    if args.inline:
        context = ms.jit(capture_mode="bytecode", jit_level=args.level, fullgraph=args.strict,
                         dynamic=0, backend="ms_backend")
        context.config["allowed_inline_modules"] = args.inline
        run = context(forward)
    else:
        run = forward if args.mode == "eager" else ms.jit(
            forward, capture_mode=args.mode, jit_level=args.level, fullgraph=args.strict,
            dynamic=0, backend="ms_backend")
    keys = list(inputs)
    if args.reverse:
        keys.reverse()
    # Exercise transitions and same-path replays before isolated mixed timing.
    schedule = keys + ([keys[0]] if args.verify_only else keys[::-1] + keys)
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
    if args.verify_only:
        print("PASS", args.case, args.variant, args.mode)
        return
    rows = []
    for key in keys * args.cycles:
        start = time.perf_counter_ns()
        result = run(*inputs[key])
        ms.runtime.synchronize()
        rows.append((key, (time.perf_counter_ns() - start) / 1e6))
    Path("times.csv").write_text("key,ms\n" + "".join(f"{k},{t}\n" for k,t in rows))
    print("PASS", args.case, args.variant, args.mode, np.median([t for k,t in rows]))


if __name__ == "__main__":
    if args.case in SEQ:
        from ablate import ablate
        options = ("original", "logs", "bias") if args.case.lower().startswith("t5") else ("original", "logs", "guard", "both")
        if args.variant not in options:
            parser.error("use original/logs/bias for T5, original/logs/guard/both for BART")
        ablate(args)
    else:
        if args.variant not in ("original", "rewrite"):
            parser.error("use original/rewrite")
        main()
