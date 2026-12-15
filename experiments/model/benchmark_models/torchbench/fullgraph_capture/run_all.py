#!/usr/bin/env python3
"""隔离运行 TorchBench 模型的 AST/Bytecode/Trace 整图捕获矩阵。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
MINDBENCH_ROOT = EXPERIMENT_DIR.parents[2]
if str(MINDBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(MINDBENCH_ROOT))

from benchmark_models.torchbench.models.registry import MODELS
from benchmark_models.torchbench.fullgraph_capture.infer_adapter import validate_layouts


FIELDS = (
    "model",
    "mode",
    "capture_mode",
    "jit_level",
    "dynamic",
    "fullgraph",
    "backend",
    "status",
    "returncode",
    "timed_out",
    "elapsed_seconds",
    "log",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--capture-modes", nargs="+", choices=("ast", "bytecode", "trace"), default=["ast", "bytecode", "trace"])
    parser.add_argument("--fullgraph", choices=("true", "false"), default="true")
    parser.add_argument("--mode", choices=("infer", "train"), default="infer")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--device-target", default="Ascend")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--out-root", type=Path, default=EXPERIMENT_DIR / "results")
    parser.add_argument("--run-name", default="")
    return parser.parse_args()


def selected_models(requested: list[str]) -> list[str]:
    if requested == ["all"]:
        return sorted(MODELS)
    unknown = sorted(set(requested) - set(MODELS))
    if unknown:
        raise SystemExit("未知模型：" + ", ".join(unknown))
    return list(dict.fromkeys(requested))


def extract_result(stdout: str) -> dict:
    prefix = "FULLGRAPH_RESULT="
    for line in reversed(stdout.splitlines()):
        prefix_index = line.find(prefix)
        if prefix_index >= 0:
            return json.loads(line[prefix_index + len(prefix):])
    return {}


def main() -> None:
    args = parse_args()
    if args.mode == "infer":
        validate_layouts(MODELS)
    models = selected_models(args.models)
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_root.resolve() / run_name
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=False)

    metadata = {
        "mode": args.mode,
        "models": models,
        "capture_modes": args.capture_modes,
        "fullgraph": args.fullgraph == "true",
        "jit_defaults": {"jit_level": "O0", "dynamic": 0, "fullgraph": args.fullgraph == "true", "backend": "ms_backend"},
        "device_target": args.device_target,
        "device_id": args.device_id,
        "repeat": args.repeat,
        "timeout": args.timeout,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = []
    total = len(models) * len(args.capture_modes)
    index = 0
    for model in models:
        for capture_mode in args.capture_modes:
            index += 1
            print(f"[{index}/{total}] model={model} capture_mode={capture_mode}", flush=True)
            command = [
                sys.executable,
                str(EXPERIMENT_DIR / "run_one.py"),
                "--model", model,
                "--capture-mode", capture_mode,
                "--fullgraph", args.fullgraph,
                "--mode", args.mode,
                "--batch-size", str(args.batch_size),
                "--device-target", args.device_target,
                "--device-id", str(args.device_id),
                "--seed", str(args.seed),
                "--repeat", str(args.repeat),
            ]
            log_path = logs_dir / f"{model}__{capture_mode}.log"
            timed_out = False
            returncode = -1
            stdout = ""
            stderr = ""
            try:
                completed = subprocess.run(
                    command,
                    env=os.environ.copy(),
                    text=True,
                    capture_output=True,
                    timeout=args.timeout,
                    check=False,
                )
                returncode = completed.returncode
                stdout = completed.stdout
                stderr = completed.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                stdout = exc.stdout or ""
                stderr = exc.stderr or ""
                if isinstance(stdout, bytes):
                    stdout = stdout.decode(errors="replace")
                if isinstance(stderr, bytes):
                    stderr = stderr.decode(errors="replace")

            log_path.write_text(
                "$ " + " ".join(command) + "\n\n[stdout]\n" + stdout + "\n[stderr]\n" + stderr,
                encoding="utf-8",
            )
            payload = extract_result(stdout)
            passed = returncode == 0 and not timed_out and payload.get("fullgraph_passed") is True
            rows.append({
                "model": model,
                "mode": args.mode,
                "capture_mode": capture_mode,
                "jit_level": "O0",
                "dynamic": 0,
                "fullgraph": args.fullgraph == "true",
                "backend": "ms_backend",
                "status": "PASS" if passed else "FAIL",
                "returncode": returncode,
                "timed_out": timed_out,
                "elapsed_seconds": payload.get("elapsed_seconds", ""),
                "log": str(log_path.relative_to(out_dir)),
            })

            # 每项结束立即更新汇总；即使手动中断，已完成结果也不会丢失。
            summary_path = out_dir / "summary.csv"
            with summary_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)

    summary_path = out_dir / "summary.csv"
    passed = sum(row["status"] == "PASS" for row in rows)
    print(f"完成：PASS={passed}, FAIL={len(rows) - passed}, summary={summary_path}")


if __name__ == "__main__":
    main()
