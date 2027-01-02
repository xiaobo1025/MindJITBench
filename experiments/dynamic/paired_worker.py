"""One fresh process per condition. Invoked in a private directory by paired.py."""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import mindspore as ms
from mindspore import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from workloads import prepare
from ablate import variant_module, src
from mechanisms import bart_guard, explicit_axes


class Masked(nn.Cell):
    def __init__(self, model):
        super().__init__(auto_prefix=False)
        self.model = model

    def construct(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          use_cache=False, return_dict=False)[0]


def build(case, variant):
    if case == "guard":
        original, fixed, inputs = bart_guard()
        return (original if variant == "original" else fixed), inputs, [], None
    fn, sample, _, _ = prepare("huggingface/" + case, 0, None)
    model = fn.__self__
    if case == "bart-base":
        mod, messages = variant_module("Bart", variant in ("logs", "fixed"),
                                       variant in ("guard", "fixed"))
        for _, cell in model.cells_and_names():
            if type(cell).__module__ == src.__name__:
                cell.__class__ = getattr(mod, type(cell).__name__)
        assert type(model).__module__ == mod.__name__
        return model.construct, {"A": sample}, messages, model
    ids, mask = sample
    interior = mask.asnumpy().copy()
    interior[0, 256] = 0
    inputs = {"A": (ids, ms.Tensor(np.ones(mask.shape, np.int32))),
              "B": sample, "C": (ids, ms.Tensor(interior))}
    if variant == "fixed":
        wrapper = Masked(model.model)
        wrapper.set_train(False)
        explicit_axes()
        fn = wrapper.construct
    return fn, inputs, [], model


def fingerprint(inputs, model):
    h = hashlib.sha256()
    def add(t):
        a = t.asnumpy()
        h.update(str((a.shape, str(a.dtype))).encode())
        h.update(np.ascontiguousarray(a))
    for group in inputs.values():
        for t in group:
            add(t)
    if model is not None:
        for p in model.get_parameters():
            add(p)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    job = json.loads(Path("job.json").read_text())
    case, variant, mode = (job[k] for k in ("case", "variant", "mode"))
    seed = job["seed"]
    random.seed(seed)
    np.random.seed(seed)
    ms.set_seed(seed)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=job["device"])
    fn, inputs, messages, model = build(case, variant)
    digest = fingerprint(inputs, model)
    dump("signature.json", dict(digest=digest, version=ms.__version__, module=ms.__file__))
    refs = Path.cwd().parent / (case + "_reference")
    reference = mode == "eager" and variant == "original"
    if reference:
        refs.mkdir(exist_ok=False)
        (refs / "digest").write_text(digest)
    elif (refs / "digest").read_text() != digest:
        raise ValueError("reference input or parameter mismatch")
    run = fn if mode == "eager" else ms.jit(fn, capture_mode=mode, jit_level=job["level"],
        fullgraph=False, backend="ms_backend", dynamic=0)
    def invoke(key):
        for message in messages:
            src.logger.warning(message)
        out = run(*inputs[key])
        # Apply the same external output contract to every full BART condition.
        raw = out.dtype
        if case == "bart-base" and raw != ms.float32:
            out = ms.ops.cast(out, ms.float32)
        ms.runtime.synchronize()
        return out, raw

    schedule = job["schedule"]
    rows = []
    ms.runtime.synchronize()
    for i, key in enumerate(schedule):
        start = time.perf_counter_ns()
        result, raw = invoke(key)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i == 0:
            first = result
        rows.append((i, key, elapsed, str(raw)))
    Path("steps.csv").write_text("step,key,ms,raw_dtype\n" +
        "".join(f"{i},{k},{t},{d}\n" for i,k,t,d in rows))

    # No host reads in the timed loop. Recheck both ends plus each transition.
    replay = schedule[:10] if case != "bart-base" else "A"
    if reference:
        for key, sample in inputs.items():
            np.save(refs / key, fn(*sample).asnumpy())
    expected = {k: np.load(refs / (k + ".npy")) for k in inputs}
    checks = []
    def validate(tag, key, tensor):
        a, b = tensor.asnumpy(), expected[key]
        compatible = a.shape == b.shape and a.dtype == b.dtype
        exact = bool(compatible and np.array_equal(a, b, equal_nan=True))
        ok = exact
        error = None
        if compatible:
            finite = np.isfinite(b)
            if np.array_equal(finite, np.isfinite(a)):
                error = float(np.max(np.abs(a[finite].astype(np.float32) - b[finite].astype(np.float32))))
            if case != "guard":
                ok = bool(finite.all() and np.allclose(a, b, atol=1e-4, rtol=1e-4))
        checks.append(dict(tag=tag, key=key, ok=ok, exact=exact, max_abs_finite=error,
                           shape=list(a.shape), dtype=str(a.dtype),
                           sample=str(a[0,0,:3].tolist()) if case == "guard" else ""))
        dump("checks.json", checks)
    validate("first", schedule[0], first)
    validate("last", schedule[-1], result)
    for i, key in enumerate(replay):
        validate("replay" + str(i), key, invoke(key)[0])
    dump("complete.json", dict(ok=all(r["ok"] for r in checks), exact=all(r["exact"] for r in checks)))


if __name__ == "__main__":
    main()
