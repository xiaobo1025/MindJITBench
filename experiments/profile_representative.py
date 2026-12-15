"""Collect isolated timing, steady/cold CPU+NPU traces and JIT IR for paper cases."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
TIMING = ROOT / "model/benchmark_models/performance/run.py"
CASES = {
    "geglu": ("subgraph/geglu", ("eager", "bytecode_O1")),
    "resblock": ("subgraph/resnet_block", ("eager", "ast_O1")),
    "resnet50": ("torchbench/resnet50", ("eager", "ast_O1")),
    "qwen3": ("model/LLMs/qwen3", ("eager", "ast_O0", "ast_O1")),
}
STAGES = ("timing", "steady", "cold", "ir")
MAIN_BATCH = "20261208_114721_746682"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def check_output(forward, run, inputs, out):
    """All four selected forward adapters return a single tensor."""
    import numpy as np
    expected = forward(*inputs).asnumpy()
    actual = run(*inputs).asnumpy()
    same = expected.shape == actual.shape and expected.dtype == actual.dtype
    tol = 1e-2 if expected.dtype.itemsize <= 2 else 1e-4
    report = dict(reference_shape=expected.shape, shape=actual.shape, dtype=str(actual.dtype),
                  reference_dtype=str(expected.dtype), atol=tol, rtol=tol, passed=False)
    if same:
        ref, got = expected.astype(np.float64), actual.astype(np.float64)
        diff = np.abs(ref - got)
        finite = bool(np.isfinite(diff).all())
        report.update(max_abs=float(diff.max()) if finite else None,
                      passed=finite and bool(np.allclose(got, ref, atol=tol, rtol=tol)))
    save(out / "numerics.json", report)
    if not report["passed"]:
        raise ValueError("Replay differs from paired PyNative reference; see numerics.json")


def worker(case, config, stage, device):
    import numpy as np
    import mindspore as ms
    from workloads import prepare
    from benchmark_models.performance.profile import experimental_config, summarize

    out = Path.cwd()
    random.seed(0)
    np.random.seed(0)
    ms.set_seed(0)
    context = dict(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=device)
    if stage == "ir":
        (out / "graphs").mkdir()
        context.update(save_graphs=2, save_graphs_path=str(out / "graphs"))
    ms.set_context(**context)
    forward, inputs, _, batch_size = prepare(case, 0, None)
    run = forward
    if config != "eager":
        mode, level = config.split("_")
        run = ms.jit(forward, capture_mode=mode, jit_level=level, fullgraph=False,
                     dynamic=0, backend="ms_backend")
    save(out / "entry.json", dict(case=case, config=config, stage=stage, device=device,
         batch_size=batch_size, forward=forward.__qualname__, inputs=summarize(inputs),
         mindspore=ms.__version__, module=ms.__file__))
    ms.runtime.synchronize()
    if stage == "ir":
        run(*inputs)
        ms.runtime.synchronize()
        return
    if stage == "steady":
        for _ in range(20):
            run(*inputs)
            ms.runtime.synchronize()
    warmup, active = (1, 4) if stage == "steady" else (0, 1)
    with ms.profiler.profile(
        activities=[ms.profiler.ProfilerActivity.CPU, ms.profiler.ProfilerActivity.NPU],
        schedule=ms.profiler.schedule(wait=0, warmup=warmup, active=active, repeat=1),
        on_trace_ready=ms.profiler.tensorboard_trace_handler(str(out / "profile")),
        experimental_config=experimental_config(ms),
    ) as prof:
        for _ in range(warmup + active):
            run(*inputs)
            ms.runtime.synchronize()
            prof.step()
    if stage == "steady" and config != "eager":
        check_output(forward, run, inputs, out)


def artifacts(out, stage):
    if stage == "timing":
        with (out / "step_raw.csv").open() as stream:
            if [int(r["step_id"]) for r in csv.DictReader(stream)] != list(range(100)):
                raise ValueError("expected 100 consecutive steps")
        paths = [out / "summary.csv", out / "step_raw.csv"]
    elif stage == "ir":
        paths = sorted((out / "graphs").rglob("*.ir"))
        if not paths:
            raise ValueError("no IR files exported")
    else:
        traces = sorted((out / "profile").rglob("ASCEND_PROFILER_OUTPUT/trace_view.json"))
        if not traces:
            raise ValueError("trace_view.json missing; check profiler export in run.log")
        paths = traces + [p.with_name("kernel_details.csv") for p in traces]
    for path in paths:
        if not path.stat().st_size:
            raise ValueError(f"empty file: {path}")
    return [str(p.relative_to(out)) for p in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--out-root", type=Path, default=ROOT / "profiling")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per isolated process")
    parser.add_argument("--list", action="store_true", help="show selected jobs without running")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device_id < 0 or args.timeout <= 0:
        parser.error("device-id must be nonnegative and timeout positive")
    if args.worker:
        worker(*args.worker, args.device_id)
        return 0
    jobs = [(case, cfg, stage) for key in dict.fromkeys(args.cases)
            for case, configs in [CASES[key]] for cfg in configs
            for stage in dict.fromkeys(args.stages) if stage != "ir" or cfg != "eager"]
    if args.list:
        for job in jobs:
            print(*job)
        return 0
    env = os.environ.copy()
    build = Path(env.get("MINDBENCH_MS_PACKAGE", "/home/ma-user/work/mindspore/build/package"))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(build), str(ROOT), env.get("PYTHONPATH"))))
    version = subprocess.check_output([sys.executable, "-c",
        "import json, mindspore as m; print(json.dumps([m.__version__,m.__file__]))"],
        env=env, text=True).strip().splitlines()[-1]
    release, module = json.loads(version)
    if release != "2.8.0":
        parser.error(f"expected MindSpore 2.8.0, found {release} at {module}")
    batch = args.out_root.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch.mkdir(parents=True)
    print(f"Results: {batch}", flush=True)
    if shutil.which("npu-smi"):
        with (batch / "device.txt").open("w") as f:
            subprocess.run(["npu-smi", "info"], stdout=f, stderr=subprocess.STDOUT)
    save(batch / "manifest.json", dict(main_batch=MAIN_BATCH, jobs=jobs, device=args.device_id,
         python=sys.executable, platform=platform.platform(), mindspore=release, module=module,
         script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(), seed=0,
         warmup_for_steady=20, profiler_warmup=1, steady_active_steps=4, cold_active_steps=1,
         environment={k:v for k,v in env.items() if k.startswith("QWEN3_") or k in
                      ("ASCEND_RT_VISIBLE_DEVICES","MINDONE_PATH","ASCEND_HOME_PATH","PYTHONPATH")}))
    status = []
    for index, (case, cfg, stage) in enumerate(jobs, 1):
        out = batch / case / cfg / stage
        out.mkdir(parents=True)
        common = ["--device-id", str(args.device_id)]
        if stage == "timing":
            mode, level = ("ast", "O0") if cfg == "eager" else cfg.split("_")
            cmd = [str(TIMING), "--_worker", "--_model", case, "--_study","compile",
                   "--_config", cfg, "--_capture-mode", mode, "--_jit-level", level,
                   "--_jit-enabled", str(cfg != "eager"), "--_out", str(out)]
        else:
            cmd = [str(SCRIPT), "--worker", case, cfg, stage]
        print(f"[{index}/{len(jobs)}] {case} {cfg} {stage}", flush=True)
        record = dict(case=case, config=cfg, stage=stage, directory=str(out.relative_to(batch)))
        try:
            with (out / "run.log").open("w") as log:
                subprocess.run([sys.executable, *cmd, *common], cwd=out, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
            record.update(status="ok", files=artifacts(out, stage))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            record.update(status="failed", error=str(exc))
            print(f"  failed: {exc}; log: {out / 'run.log'}", flush=True)
        status.append(record)
        save(batch / "status.json", status)
    failed = sum(r["status"] == "failed" for r in status)
    print(f"Completed {len(status)-failed}/{len(jobs)} jobs. Results: {batch}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
