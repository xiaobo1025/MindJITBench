#!/usr/bin/env python3
"""Profile full-model forwards under eager and MindSpore JIT."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
SUCCESS_FIELDS = (
    "model", "suite", "config", "execution_mode", "capture_mode", "jit_level",
    "fullgraph", "dynamic", "backend", "skip_first_steps", "wait_steps",
    "warmup_steps", "profile_active_steps",
    "profiler", "graphs", "metadata",
)
FAILURE_FIELDS = (
    "model", "config", "returncode", "timed_out", "timeout_seconds", "log",
)


def bool_text(value: str) -> bool:
    value = value.lower()
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=[])
    p.add_argument("--capture-modes", nargs="+", choices=("ast", "bytecode", "trace"), default=["ast", "bytecode", "trace"])
    p.add_argument("--jit-level", choices=("O0", "O1"), default="O0")
    p.add_argument("--fullgraph", type=bool_text, default=False)
    p.add_argument("--include-eager", type=bool_text, default=True)
    p.add_argument("--skip-first-steps", type=int, default=0)
    p.add_argument("--wait-steps", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--profile-active-steps", type=int, default=4)
    p.add_argument("--save-graphs", type=bool_text, default=False)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device-target", default="Ascend")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--out-root", type=Path, default=HERE / "results" / "profiling")
    p.add_argument("--run-name", default="")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_model", default="", help=argparse.SUPPRESS)
    p.add_argument("--_config", default="", help=argparse.SUPPRESS)
    p.add_argument("--_capture-mode", default="ast", help=argparse.SUPPRESS)
    p.add_argument("--_jit-enabled", type=bool_text, default=True, help=argparse.SUPPRESS)
    p.add_argument("--_out", type=Path, help=argparse.SUPPRESS)
    return p.parse_args()


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def selected_models(requested):
    from benchmark_models.registry import MODELS
    names = []
    for value in requested:
        if value in MODELS:
            names.append(value)
            continue
        matches = [name for name in MODELS if name.split("/", 1)[1] == value]
        if len(matches) != 1:
            raise SystemExit(f"model {value!r} is unknown or ambiguous; use suite/model")
        names.append(matches[0])
    return list(dict.fromkeys(names))


def experimental_config(ms):
    from mindspore.profiler import AicoreMetrics, ExportType
    return ms.profiler._ExperimentalConfig(
        profiler_level=ms.profiler.ProfilerLevel.Level2,
        aic_metrics=AicoreMetrics.AiCoreNone,
        mstx=False,
        export_type=[ExportType.Text],
    )


def summarize(value):
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (tuple, list)):
        return [summarize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): summarize(item) for key, item in value.items()}
    return type(value).__name__


def worker(args):
    import numpy as np
    import mindspore as ms
    from benchmark_models.registry import create_case
    from benchmark_models.torchbench.fullgraph_capture.infer_adapter import prepare_infer

    random.seed(args.seed)
    np.random.seed(args.seed)
    ms.set_seed(args.seed)
    out = args._out.resolve()
    profiler_dir = out / "profiler"
    graphs_dir = out / "graphs"
    profiler_dir.mkdir(parents=True, exist_ok=True)
    if args.save_graphs:
        graphs_dir.mkdir(parents=True, exist_ok=True)
    context = {
        "mode": ms.PYNATIVE_MODE,
        "device_target": args.device_target,
        "device_id": args.device_id,
        "pynative_synchronize": True,
    }
    if args.save_graphs:
        context.update(save_graphs=True, save_graphs_path=str(graphs_dir))
    ms.set_context(**context)

    case = create_case(args._model, "infer", args.batch_size or None)
    forward, inputs = prepare_infer(case)
    if args._jit_enabled:
        run = ms.jit(
            capture_mode=args._capture_mode,
            jit_level=args.jit_level,
            dynamic=0,
            fullgraph=args.fullgraph,
            backend="ms_backend",
        )(forward)
    else:
        run = forward

    output = None
    with ms.profiler.profile(
        activities=[ms.profiler.ProfilerActivity.CPU, ms.profiler.ProfilerActivity.NPU],
        schedule=ms.profiler.schedule(
            wait=args.wait_steps, warmup=args.warmup_steps,
            active=args.profile_active_steps, repeat=1,
            skip_first=args.skip_first_steps,
        ),
        on_trace_ready=ms.profiler.tensorboard_trace_handler(str(profiler_dir)),
        experimental_config=experimental_config(ms),
    ) as profiler:
        total_steps = (
            args.skip_first_steps + args.wait_steps
            + args.warmup_steps + args.profile_active_steps
        )
        for _ in range(total_steps):
            output = run(*inputs)
            profiler.step()

    metadata = {
        "model": args._model,
        "suite": args._model.split("/", 1)[0],
        "config": args._config,
        "execution_mode": "jit" if args._jit_enabled else "eager",
        "jit_enabled": args._jit_enabled,
        "capture_mode": args._capture_mode if args._jit_enabled else None,
        "jit_level": args.jit_level if args._jit_enabled else None,
        "fullgraph": args.fullgraph if args._jit_enabled else None,
        "dynamic": 0 if args._jit_enabled else None,
        "backend": "ms_backend" if args._jit_enabled else None,
        "case_class": type(case).__name__,
        "cell_class": type(forward.__self__).__name__,
        "forward_qualname": forward.__qualname__,
        "batch_size": case.batch_size,
        "seed": args.seed,
        "device_target": args.device_target,
        "device_id": args.device_id,
        "skip_first_steps": args.skip_first_steps,
        "wait_steps": args.wait_steps,
        "warmup_steps": args.warmup_steps,
        "profile_active_steps": args.profile_active_steps,
        "profiler_level": "Level2",
        "save_graphs": args.save_graphs,
        "profiler_dir": str(profiler_dir),
        "graphs_dir": str(graphs_dir) if args.save_graphs else None,
        "output": summarize(output),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def configs(args):
    result = []
    if args.include_eager:
        result.append(("eager", False, "ast"))
    result.extend((f"{mode}_{args.jit_level}", True, mode) for mode in args.capture_modes)
    return result


def main():
    args = parse_args()
    if min(args.skip_first_steps, args.wait_steps, args.warmup_steps) < 0:
        raise SystemExit("require skip-first-steps, wait-steps and warmup-steps >= 0")
    if args.profile_active_steps <= 0:
        raise SystemExit("require profile-active-steps > 0")
    if args._worker:
        worker(args)
        return
    if not args.models:
        raise SystemExit("--models requires at least one model")
    models = selected_models(args.models)
    matrix = configs(args)
    root = args.out_root.resolve() / (args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    (root / "logs").mkdir(parents=True, exist_ok=False)
    run_metadata = {
        "models": models,
        "configs": [name for name, _, _ in matrix],
        "jit_level": args.jit_level,
        "fullgraph": args.fullgraph,
        "skip_first_steps": args.skip_first_steps,
        "wait_steps": args.wait_steps,
        "warmup_steps": args.warmup_steps,
        "profile_active_steps": args.profile_active_steps,
        "first_call_included": args.skip_first_steps == 0,
        "profiler_level": "Level2",
        "save_graphs": args.save_graphs,
        "seed": args.seed,
        "device_target": args.device_target,
        "device_id": args.device_id,
        "timeout": args.timeout,
    }
    (root / "metadata.json").write_text(json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    successes, failures = [], []
    total = len(models) * len(matrix)
    for index, (model, (name, enabled, mode)) in enumerate(((m, c) for m in models for c in matrix), 1):
        tag = model.replace("/", "__") + "__" + name
        out = root / "items" / tag
        out.mkdir(parents=True)
        log = root / "logs" / f"{tag}.log"
        command = [
            sys.executable, str(Path(__file__).resolve()), "--_worker",
            "--_model", model, "--_config", name,
            "--_jit-enabled", str(enabled).lower(), "--_capture-mode", mode,
            "--jit-level", args.jit_level, "--fullgraph", str(args.fullgraph).lower(),
            "--skip-first-steps", str(args.skip_first_steps),
            "--wait-steps", str(args.wait_steps),
            "--warmup-steps", str(args.warmup_steps),
            "--profile-active-steps", str(args.profile_active_steps),
            "--save-graphs", str(args.save_graphs).lower(),
            "--batch-size", str(args.batch_size), "--seed", str(args.seed),
            "--device-target", args.device_target, "--device-id", str(args.device_id),
            "--_out", str(out),
        ]
        print(f"[{index}/{total}] model={model} config={name}", flush=True)
        timed_out = False
        with log.open("w", encoding="utf-8") as handle:
            try:
                completed = subprocess.run(
                    command, stdout=handle, stderr=subprocess.STDOUT,
                    timeout=args.timeout if args.timeout > 0 else None,
                    env=os.environ.copy(),
                )
                returncode = completed.returncode
            except subprocess.TimeoutExpired:
                timed_out, returncode = True, 124
                handle.write(f"\n[TIMEOUT] worker exceeded {args.timeout} seconds.\n")
        if returncode:
            failures.append({
                "model": model, "config": name, "returncode": returncode,
                "timed_out": timed_out, "timeout_seconds": args.timeout,
                "log": str(log.relative_to(root)),
            })
        else:
            metadata_path = out / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            successes.append({
                **metadata,
                "profiler": str((out / "profiler").relative_to(root)),
                "graphs": str((out / "graphs").relative_to(root)) if args.save_graphs else "",
                "metadata": str(metadata_path.relative_to(root)),
            })
        write_csv(root / "profile_success.csv", SUCCESS_FIELDS, successes)
        write_csv(root / "profile_failures.csv", FAILURE_FIELDS, failures)
    print(f"profile_results={root}; success={len(successes)} failure={len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
