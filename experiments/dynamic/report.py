"""Read local, completed pilot runs. No device or paper data required."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def describe(log):
    text = log.read_text(errors="replace")
    folder = RUNS / Path(text.splitlines()[0]).name
    settings = folder / "settings.json"
    if not settings.exists():
        return
    s = json.loads(settings.read_text())
    checks = folder / "checks.jsonl"
    data = [json.loads(x) for x in checks.read_text().splitlines()] if checks.exists() else []
    times = folder / "times.csv"
    ms = []
    if times.exists():
        with times.open() as f:
            ms = [float(r["ms"]) for r in csv.DictReader(f)]
    if "Data-dependent conditional control flow is not supported" in text:
        status = "tensor_if"
    elif "Unsupported function" in text and "logger.warning(" in text.split("From user code:")[-1]:
        status = "logger"
    elif "SystemError: no locals" in text:
        status = "no_locals"
    elif "must be call" in text and "transpose(1, 2)" not in text:
        status = "PI_internal_error"
    elif "transpose(1, 2)" in text and not ms:
        status = "attention_transpose"
    elif data and data[-1].get("actual") != data[-1].get("expected"):
        status = "dtype_mismatch"
    elif "PASS " in text and ms:
        status = "replay_ok"
    elif "ms.Tensor(self.long_factor" in text and not ms:
        status = "factor_construction"
    elif "Not equal to tolerance" in text:
        status = "value_mismatch"
    elif "Traceback (most recent call last)" in text:
        status = "error"
    else:
        status = "incomplete"
    steady = ""
    if status == "replay_ok" and len(ms) == 100 and s["case"].startswith(("bart-", "t5-")):
        steady = round(statistics.mean(sorted(ms[20:])[20:60]), 6)
    return dict(run=folder.name[:22], case=s["case"], variant=s["variant"],
                mode=s["mode"], level=s["level"], strict=int(s["strict"]),
                precompute=int(s.get("precompute", False)), axes=int(s.get("axes", False)), restore_fp32=int(s.get("restore_fp32", False)),
                reverse=int(s.get("reverse", False)), status=status, checks=len(data),
                input_order="".join(r.get("key", "") for r in data),
                actual_dtype=data[-1].get("actual","") if data else "",
                reference_dtype=data[-1].get("expected","") if data else "",
                max_abs=max((float(r["max_abs"]) for r in data), default=""),
                exact_values=int(all(r["exact"] for r in data)) if data else "",
                calls=len(ms), steady_ms=steady)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latest", action="store_true", help="last attempt per experimental condition")
    args = parser.parse_args()
    rows = sorted((r for log in RUNS.glob("log.*") if (r := describe(log))), key=lambda r: r["run"])
    if args.latest:
        keys = ("case", "variant", "mode", "level", "strict", "precompute", "axes", "restore_fp32", "reverse")
        rows = list({tuple(r[k] for k in keys): r for r in rows}.values())
    if not rows:
        sys.exit("No runs with settings.json")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: r["run"]))
