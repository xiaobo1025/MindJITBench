#!/usr/bin/env python3
"""Single-model capture-mode timer.

Each model directory keeps a copy of this file as run_capture_modes.py. It
imports only the local model.py, then runs baseline/AST/Bytecode/Trace in
independent worker processes.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import model as model_module


HERE = Path(__file__).resolve().parent
MODES = {"baseline": None, "ast": "ast", "bytecode": "bytecode", "trace": "trace"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=list(MODES))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--steady-start", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device-target", default="Ascend")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--backend", default="ms_backend")
    parser.add_argument("--jit-level", default="O0")
    parser.add_argument(
        "--mode-timeout",
        type=int,
        default=int(os.environ.get("CAPTURE_MODE_TIMEOUT_SECONDS", "900")),
        help="seconds before killing one mode worker; 0 disables timeout",
    )
    parser.add_argument("--out-root", type=Path, default=HERE / "results")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_mode", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_out", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def middle50_mean(values: list[float]):
    """Mean after dropping the lower and upper quartiles."""
    if not values:
        raise ValueError("cannot summarize an empty sequence")
    ordered = sorted(values)
    trim = len(ordered) // 4
    middle = ordered[trim:len(ordered) - trim] if trim else ordered
    return statistics.fmean(middle)


def build_comparisons(summaries: list[dict]):
    by_mode = {row["capture_mode"]: row for row in summaries}
    baseline = by_mode.get("baseline")
    if baseline is None:
        return []
    baseline_time = float(baseline["steady_middle50_mean_ms"])
    rows = []
    for mode, row in by_mode.items():
        if mode == "baseline":
            continue
        capture_time = float(row["steady_middle50_mean_ms"])
        rows.append({
            "model": row["model"],
            "capture_mode": mode,
            "baseline_middle50_mean_ms": baseline_time,
            "capture_middle50_mean_ms": capture_time,
            "speedup_vs_pynative": baseline_time / capture_time,
        })
    return rows


def tensor_numpy(value):
    if hasattr(value, "asnumpy"):
        return value.asnumpy()
    if isinstance(value, (tuple, list)):
        return np.concatenate([tensor_numpy(item).reshape(-1) for item in value])
    raise TypeError(f"unsupported output type: {type(value)!r}")


def run_worker(args):
    import mindspore as ms
    from mindspore import jit

    ms.set_seed(args.seed)
    ms.set_context(
        mode=ms.PYNATIVE_MODE,
        device_target=args.device_target,
        device_id=args.device_id,
    )

    net = model_module.create_model()
    net.set_train(False)
    inputs = model_module.make_inputs(args.seed)

    def forward(*values):
        return net(*values)

    capture_mode = MODES[args._mode]
    run = forward if capture_mode is None else jit(
        forward,
        capture_mode=capture_mode,
        backend=args.backend,
        jit_level=args.jit_level,
    )

    rows = []
    output = None
    ms.runtime.synchronize()
    for step in range(args.steps):
        started = time.perf_counter_ns()
        output = run(*inputs)
        ms.runtime.synchronize()
        duration_ms = (time.perf_counter_ns() - started) / 1e6
        phase = "step0" if step == 0 else (
            "transition" if step < args.steady_start else "steady"
        )
        rows.append({
            "model": model_module.MODEL_NAME,
            "capture_mode": args._mode,
            "step_id": step,
            "phase": phase,
            "duration_ms": duration_ms,
        })

    reference = forward(*inputs)
    ms.runtime.synchronize()
    actual = tensor_numpy(output).astype(np.float32, copy=False)
    expected = tensor_numpy(reference).astype(np.float32, copy=False)
    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {expected.shape}")
    if not np.all(np.isfinite(actual)):
        raise AssertionError("captured output contains NaN or Inf")
    max_abs_diff = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, rtol=1e-2, atol=3e-2):
        raise AssertionError(f"correctness failed, max_abs_diff={max_abs_diff}")

    steady = [row["duration_ms"] for row in rows if row["phase"] == "steady"]
    summary = {
        "model": model_module.MODEL_NAME,
        "capture_mode": args._mode,
        "step0_ms": rows[0]["duration_ms"],
        "steady_middle50_mean_ms": middle50_mean(steady),
        "max_abs_diff": max_abs_diff,
        "correctness_passed": True,
    }
    write_csv(args._out / "step_raw.csv", rows)
    write_csv(args._out / "summary.csv", [summary])


def validate(args):
    unknown_modes = sorted(set(args.modes) - set(MODES))
    if unknown_modes:
        raise SystemExit(f"unknown modes: {', '.join(unknown_modes)}")
    if args.steps < 2 or not 1 <= args.steady_start < args.steps:
        raise SystemExit("require steps >= 2 and 1 <= steady-start < steps")


def main():
    args = parse_args()
    if args._worker:
        run_worker(args)
        return

    validate(args)
    root = args.out_root / (args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    root.mkdir(parents=True, exist_ok=False)
    failures = []
    summaries = []
    raw_rows = []

    for mode in args.modes:
        out = root / mode
        out.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--_worker", "--_mode", mode, "--_out", str(out),
            "--steps", str(args.steps), "--steady-start", str(args.steady_start),
            "--seed", str(args.seed), "--device-target", args.device_target,
            "--device-id", str(args.device_id), "--backend", args.backend,
            "--jit-level", args.jit_level,
        ]
        timeout_seconds = args.mode_timeout if args.mode_timeout > 0 else None
        timed_out = False
        with (out / "run.log").open("w", encoding="utf-8") as log:
            try:
                completed = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_seconds,
                )
                returncode = completed.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                returncode = 124
                log.write(
                    f"\n[TIMEOUT] mode worker exceeded {timeout_seconds} seconds "
                    "and was killed by the parent runner.\n"
                )
        if returncode:
            failures.append({
                "model": model_module.MODEL_NAME,
                "capture_mode": mode,
                "returncode": returncode,
                "timed_out": timed_out,
                "timeout_seconds": timeout_seconds or "",
                "log": str(out / "run.log"),
            })
            continue
        with (out / "summary.csv").open(newline="", encoding="utf-8") as handle:
            summaries.extend(csv.DictReader(handle))
        with (out / "step_raw.csv").open(newline="", encoding="utf-8") as handle:
            raw_rows.extend(csv.DictReader(handle))

    write_csv(root / "summary.csv", summaries)
    write_csv(root / "step_raw.csv", raw_rows)
    write_csv(root / "comparison.csv", build_comparisons(summaries))
    write_csv(root / "failures.csv", failures)
    print(f"results={root}")
    if failures:
        print(f"failures={len(failures)}; see {root / 'failures.csv'}")


if __name__ == "__main__":
    main()
