"""Controlled 2x2 experiment on the existing BART port, plus T5 log control."""
import ast
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import mindspore as ms

from workloads import prepare
from benchmark_models.huggingface import seq2seq_models as src

GUARD = """        if x.dtype == ms.float16:
            bad = ops.logical_or(ops.isinf(x).any(), ops.isnan(x).any())
            x = ops.where(bad, ops.clamp(x, min=-64504.0, max=64504.0), x)
"""


def variant_module(family, move_log, tensor_guard, expand_bias=False):
    """Only edit a private source copy. Retain the module's logger and warning text."""
    source = Path(src.__file__).read_text()
    if expand_bias:
        assert family == "T5" and move_log
        old = "embedding(buckets).transpose((2, 0, 1))[None, :, :, :]"
        assert source.count(old) == 1
        source = source.replace(old, "ops.expand_dims(embedding(buckets).transpose((2, 0, 1)), 0)")
    lines = source.splitlines(True)
    classes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)}
    def body(name):
        return next(n.body for n in classes[name].body if getattr(n, "name", "") == "construct")
    logs = body(family + "ForConditionalGeneration")[:3]
    messages = []
    for node in logs:
        assert ast.unparse(node.value.func) == "logger.warning"
        if move_log:
            messages.append(ast.literal_eval(node.value.args[0]))
            for i in range(node.lineno - 1, node.end_lineno):
                lines[i] = "\n"
    if tensor_guard:
        assert family == "Bart"
        guard = body("BartEncoderBlock")[-2]
        assert isinstance(guard, ast.If) and "ops.isinf" in ast.unparse(guard.test)
        lines[guard.lineno-1:guard.end_lineno] = [GUARD]
    path = Path.cwd() / "variant.py"
    path.write_text("".join(lines))
    spec = importlib.util.spec_from_file_location("variant", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.logger = src.logger
    return mod, messages


def ablate(args):
    family = "Bart" if args.case.lower().startswith("bart") else "T5"
    move = args.variant in ("logs", "both", "bias")
    guard = args.variant in ("guard", "both")
    forward, sample, _, _ = prepare("huggingface/" + args.case, 0, None)
    model = forward.__self__
    expected = forward(*sample).asnumpy().copy()
    assert np.isfinite(expected).all()
    mod, messages = variant_module(family, move, guard, args.variant == "bias")
    # Restrict the switch to this child process. Reuse the same cells and weights.
    # Keep all local helper classes in the same module as the compiled entry.
    # Splitting them across files changes Bytecode's default inlining policy.
    for _, cell in model.cells_and_names():
        if type(cell).__module__ == src.__name__:
            cell.__class__ = getattr(mod, type(cell).__name__)
    assert type(model).__module__ == mod.__name__
    forward = model.construct
    run = forward if args.mode == "eager" else ms.jit(
        forward, capture_mode=args.mode, jit_level=args.level, fullgraph=args.strict,
        dynamic=0, backend="ms_backend")
    rows = []
    ms.runtime.synchronize()
    for step in range(1 + args.cycles):
        if not args.verify_only:
            start = time.perf_counter_ns()
        for message in messages:
            src.logger.warning(message)
        result = run(*sample)
        if args.restore_fp32:
            assert expected.dtype == np.float32
            result = ms.ops.cast(result, ms.float32)
        ms.runtime.synchronize()
        if not args.verify_only:
            rows.append((time.perf_counter_ns()-start)/1e6)
        if step in (0, args.cycles):
            actual = result.asnumpy()
            print("output", actual.shape, actual.dtype, "eager", expected.shape, expected.dtype, flush=True)
            assert actual.shape == expected.shape
            assert np.isfinite(actual).all()
            diff = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
            error = float(diff.max())
            tol = 1e-2 if expected.dtype == np.float16 else 1e-4
            close = bool(np.allclose(actual, expected, rtol=tol, atol=tol))
            with open("checks.jsonl", "a") as f:
                print(json.dumps(dict(step=step, shape=actual.shape, actual=str(actual.dtype),
                                      expected=str(expected.dtype), max_abs=error, mean_abs=float(diff.mean()),
                                      close=close, tol=tol, exact=bool(np.array_equal(actual, expected)))), file=f)
            assert actual.dtype == expected.dtype and close, "failed output validation"
    if args.verify_only:
        print("PASS", args.case, args.variant, args.mode)
        return
    Path("times.csv").write_text("step,ms\n" + "".join(f"{i},{t}\n" for i,t in enumerate(rows)))
    print("PASS", args.case, args.variant, args.mode, np.median(rows[1:]))
