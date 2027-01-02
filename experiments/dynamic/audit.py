"""Join the paper's 69 models to existing capture reports. No MindSpore import."""
import argparse
import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PAPER = EXP.parent / "TPDS-paper/representative"
JIT = [f"{mode}_O{level}" for mode in ("ast", "bytecode", "trace") for level in (0, 1)]
# Manual source review, separate from observed stop locations.
SITES = {
    "huggingface/biogpt": "mask.any (adapter)",
    "huggingface/Phi-4-mini-instruct": "LongRoPE threshold (MindOne)",
    "huggingface/bart-base": "FP16 overflow + logging",
    "huggingface/bart-large-cnn": "FP16 overflow + logging",
    "huggingface/BartForConditionalGeneration": "logging; FP16 guard not requested",
    **{"huggingface/" + name: "logging" for name in
       ("t5-base", "t5-small", "T5ForConditionalGeneration")},
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def classify(log):
    if "Data-dependent conditional control flow is not supported" in log:
        return "tensor_if"
    if "Unsupported function" in log and "logger.warning(" in log.split("From user code:")[-1]:
        return "logger"
    if "Unsupported function" in log:
        return "unsupported_other"
    if "RuntimeError:" in log:
        return "runtime_error"
    raise ValueError("unclassified failure")


def audit(raw):
    timing = {(r["workload"], r["config"]): r for r in read(PAPER / "all-metrics.csv")
              if not r["workload"].startswith(("ops/", "subgraph/"))}
    checks = {(r["case"], r["config"]): r for r in read(PAPER / "capture-selected.csv")}
    models = sorted({k[0] for k in timing})
    assert len(models) == 69 and set(SITES) <= set(models)
    saved = {} if raw else {r["model"]: r for r in read(HERE / "inventory.csv")}
    results = []
    for name in models:
        row = {"model": name, "review_site": SITES.get(name, "unconfirmed")}
        for c in JIT:
            report = checks[name, c]
            assert timing[name, c]["status"] == report["timing_status"]
            row[c + "_default"] = report["timing_status"]
            row[c + "_mindir" if c.startswith("trace") else c + "_strict"] = report["outcome"]
            if c.startswith("bytecode"):
                column = c + "_strict_result"
                row[c + "_batch"] = report["batch"]
                if report["outcome"] == "pass":
                    row[column] = "pass"
                elif raw:
                    log = EXP / "fullgraph" / report["batch"] / name / c / "capture/run.log"
                    row[column] = classify(log.read_text(errors="replace"))
                else:
                    row[column] = saved[name][column]
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="recheck local fullgraph logs")
    parser.add_argument("--write", action="store_true", help="regenerate inventory from raw logs")
    args = parser.parse_args()
    rows = audit(args.raw or args.write)
    if args.write:
        with (HERE / "inventory.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    assert rows == read(HERE / "inventory.csv")
    print("models", len(rows))
    for level in ("O0", "O1"):
        print(level, Counter(r[f"bytecode_{level}_strict_result"] for r in rows))
    print("strict results differ across levels", sum(
        r["bytecode_O0_strict_result"] != r["bytecode_O1_strict_result"] for r in rows))
