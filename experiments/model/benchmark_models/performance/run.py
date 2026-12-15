#!/usr/bin/env python3
"""Forward-only performance benchmark for all registered full models."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
FAILURE_FIELDS = (
    "model", "study", "config", "returncode", "timed_out", "log",
)
FIELDS = (
    "model", "suite", "study", "config", "execution_mode", "jit_enabled",
    "case_class", "cell_class", "forward_qualname", "seed", "capture_mode",
    "fullgraph", "jit_level", "dynamic", "backend", "batch_size", "step0_ms",
    "step0_speedup_vs_eager",
    "steady_middle50_mean_ms", "steady_median_ms", "steady_mean_ms",
    "steady_std_ms", "steady_min_ms", "steady_max_ms", "steady_samples",
    "speedup_vs_eager", "step0_overhead_vs_eager_ms",
    "steady_saving_vs_eager_ms", "break_even_steps_vs_eager",
    "control_variables_match",
)


def bool_text(value: str) -> bool:
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value.lower() == "true"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--study", choices=("capture", "compile", "all"), default="all")
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--suites", nargs="+", choices=("torchbench", "huggingface", "timm"), default=["torchbench", "huggingface", "timm"])
    p.add_argument("--capture-modes", nargs="+", choices=("ast", "bytecode", "trace"), default=["ast", "bytecode", "trace"])
    p.add_argument("--fullgraphs", nargs="+", type=bool_text, default=[False, True])
    p.add_argument("--jit-levels", nargs="+", choices=("O0", "O1"), default=["O0", "O1"])
    p.add_argument("--compile-capture-mode", choices=("ast", "bytecode", "trace"), default="ast")
    p.add_argument("--compile-capture-modes", nargs="+", choices=("ast", "bytecode", "trace"), default=None)
    p.add_argument("--compile-fullgraph", type=bool_text, default=False)
    p.add_argument("--include-eager", type=bool_text, default=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--steady-start", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device-target", default="Ascend")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--out-root", type=Path, default=HERE / "results")
    p.add_argument("--run-name", default="")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_model", default="", help=argparse.SUPPRESS)
    p.add_argument("--_study", default="", help=argparse.SUPPRESS)
    p.add_argument("--_config", default="", help=argparse.SUPPRESS)
    p.add_argument("--_capture-mode", default="", help=argparse.SUPPRESS)
    p.add_argument("--_fullgraph", type=bool_text, default=False, help=argparse.SUPPRESS)
    p.add_argument("--_jit-level", default="", help=argparse.SUPPRESS)
    p.add_argument("--_jit-enabled", type=bool_text, default=True, help=argparse.SUPPRESS)
    p.add_argument("--_out", type=Path, help=argparse.SUPPRESS)
    return p.parse_args()


def middle50_mean(values):
    ordered = sorted(values)
    trim = len(ordered) // 4
    middle = ordered[trim:len(ordered) - trim] if trim else ordered
    return statistics.fmean(middle)


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        names = fields or (list(rows[0]) if rows else [])
        if not names:
            return
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def worker(args):
    import numpy as np
    import mindspore as ms
    sys.path.insert(0, str(ROOT.parent))
    from workloads import prepare

    # Every isolated eager/JIT worker reconstructs exactly the same case and inputs.
    random.seed(args.seed)
    np.random.seed(args.seed)
    ms.set_seed(args.seed)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device_target, device_id=args.device_id)
    forward, inputs, case_name, batch_size = prepare(args._model, args.seed, args.batch_size)
    if args._jit_enabled:
        run = ms.jit(
            capture_mode=args._capture_mode, fullgraph=args._fullgraph,
            jit_level=args._jit_level, dynamic=0, backend="ms_backend",
        )(forward)
    else:
        run = forward

    rows = []
    ms.runtime.synchronize()
    for step in range(args.steps):
        started = time.perf_counter_ns()
        run(*inputs)
        ms.runtime.synchronize()
        phase = "step0" if step == 0 else ("transition" if step < args.steady_start else "steady")
        rows.append({"step_id": step, "phase": phase, "duration_ms": (time.perf_counter_ns() - started) / 1e6})
    steady = [row["duration_ms"] for row in rows if row["phase"] == "steady"]
    common = {
        "model": args._model, "suite": args._model.split("/", 1)[0],
        "study": args._study, "config": args._config,
        "execution_mode": "jit" if args._jit_enabled else "eager",
        "jit_enabled": args._jit_enabled,
        "case_class": case_name,
        "cell_class": type(getattr(forward, "__self__", forward)).__name__,
        "forward_qualname": forward.__qualname__,
        "seed": args.seed,
        "capture_mode": args._capture_mode if args._jit_enabled else "",
        "fullgraph": args._fullgraph if args._jit_enabled else "",
        "jit_level": args._jit_level if args._jit_enabled else "",
        "dynamic": 0 if args._jit_enabled else "",
        "backend": "ms_backend" if args._jit_enabled else "",
        "batch_size": batch_size,
    }
    summary = {
        **common, "step0_ms": rows[0]["duration_ms"],
        "steady_middle50_mean_ms": middle50_mean(steady),
        "steady_median_ms": statistics.median(steady),
        "steady_mean_ms": statistics.fmean(steady),
        "steady_std_ms": statistics.pstdev(steady) if len(steady) > 1 else 0.0,
        "steady_min_ms": min(steady), "steady_max_ms": max(steady),
        "steady_samples": len(steady),
    }
    write_csv(args._out / "step_raw.csv", [{**common, **row} for row in rows])
    write_csv(args._out / "summary.csv", [summary])


def configs(args):
    studies = ("capture", "compile") if args.study == "all" else (args.study,)
    result = []
    for study in studies:
        if args.include_eager:
            result.append((study, "eager", False, "", False, ""))
        if study == "capture":
            for mode in args.capture_modes:
                for fullgraph in args.fullgraphs:
                    result.append((study, f"{mode}_fullgraph_{str(fullgraph).lower()}", True, mode, fullgraph, "O0"))
        else:
            compile_modes = args.compile_capture_modes or [args.compile_capture_mode]
            for mode in compile_modes:
                for level in args.jit_levels:
                    name = f"{mode}_{level}" if args.compile_capture_modes else level
                    result.append((study, name, True, mode, args.compile_fullgraph, level))
    return result


def selected_models(args):
    from benchmark_models.registry import MODELS
    available = [name for name in sorted(MODELS) if name.split("/", 1)[0] in args.suites]
    if args.models == ["all"]:
        return available
    names = []
    for value in args.models:
        if "/" in value:
            names.append(value)
        else:
            matches = [name for name in available if name.split("/", 1)[1] == value]
            if len(matches) != 1:
                raise SystemExit(f"model {value!r} is unknown or ambiguous; use suite/model")
            names.append(matches[0])
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise SystemExit("unknown models: " + ", ".join(unknown))
    return list(dict.fromkeys(names))


def add_comparisons(rows):
    baselines = {(r["model"], r["study"]): r for r in rows if r["config"] == "eager"}
    for row in rows:
        if row["config"] == "eager":
            continue
        base = baselines.get((row["model"], row["study"]))
        if not base:
            continue
        controlled_fields = (
            "case_class", "cell_class", "forward_qualname", "seed", "batch_size",
        )
        mismatches = [
            field for field in controlled_fields
            if str(row.get(field, "")) != str(base.get(field, ""))
        ]
        if mismatches:
            raise RuntimeError(
                f"unfair eager/JIT comparison for {row['model']} ({row['study']}/"
                f"{row['config']}): mismatched {', '.join(mismatches)}"
            )
        row["control_variables_match"] = True
        base_steady = float(base["steady_middle50_mean_ms"])
        steady = float(row["steady_middle50_mean_ms"])
        overhead = float(row["step0_ms"]) - float(base["step0_ms"])
        saving = base_steady - steady
        row["step0_speedup_vs_eager"] = float(base["step0_ms"]) / float(row["step0_ms"])
        row["speedup_vs_eager"] = base_steady / steady
        row["step0_overhead_vs_eager_ms"] = overhead
        row["steady_saving_vs_eager_ms"] = saving
        row["break_even_steps_vs_eager"] = max(0.0, overhead / saving) if saving > 0 else ""


def main():
    args = parse_args()
    if args.steps < 2 or not 1 <= args.steady_start < args.steps:
        raise SystemExit("require steps >= 2 and 1 <= steady-start < steps")
    if args._worker:
        worker(args)
        return
    models = selected_models(args)
    matrix = configs(args)
    out = args.out_root.resolve() / (args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    (out / "logs").mkdir(parents=True, exist_ok=False)
    (out / "metadata.json").write_text(json.dumps(vars(args) | {"models": models}, default=str, ensure_ascii=False, indent=2) + "\n")
    summaries, failures, raw = [], [], []
    total = len(models) * len(matrix)
    for index, (model, config) in enumerate(((m, c) for m in models for c in matrix), 1):
        study, name, enabled, capture_mode, fullgraph, jit_level = config
        tag = model.replace("/", "__") + f"__{study}__{name}"
        item_out = out / "items" / tag
        item_out.mkdir(parents=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--_worker", "--_model", model,
                   "--_study", study, "--_config", name, "--_jit-enabled", str(enabled).lower(),
                   "--_capture-mode", capture_mode or "ast", "--_fullgraph", str(fullgraph).lower(),
                   "--_jit-level", jit_level or "O0", "--_out", str(item_out), "--steps", str(args.steps),
                   "--steady-start", str(args.steady_start), "--batch-size", str(args.batch_size),
                   "--seed", str(args.seed), "--device-target", args.device_target, "--device-id", str(args.device_id)]
        print(f"[{index}/{total}] model={model} study={study} config={name}", flush=True)
        log = out / "logs" / f"{tag}.log"
        try:
            with log.open("w", encoding="utf-8") as handle:
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, timeout=args.timeout, env=os.environ.copy())
            rc, timed = result.returncode, False
        except subprocess.TimeoutExpired:
            rc, timed = 124, True
        if rc:
            failures.append({"model": model, "study": study, "config": name, "returncode": rc, "timed_out": timed, "log": str(log.relative_to(out))})
        else:
            with (item_out / "summary.csv").open(newline="", encoding="utf-8") as handle:
                summaries.extend(csv.DictReader(handle))
            with (item_out / "step_raw.csv").open(newline="", encoding="utf-8") as handle:
                raw.extend(csv.DictReader(handle))
        add_comparisons(summaries)
        write_csv(out / "summary.csv", summaries, FIELDS)
        write_csv(out / "step_raw.csv", raw)
        write_csv(out / "failures.csv", failures, FAILURE_FIELDS)
    print(f"results={out}; pass={len(summaries)} fail={len(failures)}")


if __name__ == "__main__":
    main()
