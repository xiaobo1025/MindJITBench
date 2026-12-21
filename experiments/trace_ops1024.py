"""补齐图 5 的直接算子入口，按首次前向 MindIR 审计，结果仅写入新批次。"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import paper30

PAPER = paper30.METRICS.parent
sys.path.insert(0, str(PAPER))
from audit_trace import inspect_graph

CONFIGS = ("trace_O0", "trace_O1")


def plan():
    cases = [w for w in paper30.matrix()[0] if w.startswith("ops/") and w.endswith("/1024")]
    with (PAPER / "trace-mindir.csv").open() as stream:
        old = {(r["case"], r["config"]): r for r in csv.DictReader(stream)
               if r["case"] in cases and r["result"] in ("pass", "incomplete", "no_graph")}
    if len(cases) != 13 or any(((w, CONFIGS[0]) in old) != ((w, CONFIGS[1]) in old) for w in cases):
        raise ValueError("Expected 13 operators with matching O0/O1 coverage")
    return cases, old, [w for w in cases if (w, CONFIGS[0]) not in old]


def audit(batch, cases, old):
    rows = []
    for w in cases:
        for cfg in CONFIGS:
            if (w, cfg) in old:
                rows.append(old[w, cfg])
                continue
            folder = batch / w / cfg / "capture"
            row = dict(case=w, config=cfg, batch=batch.name, result="review")
            try:
                e = json.loads((folder/"evidence.json").read_text())
                if (e["case"], e["config"], e["direct_op"]) != (w, cfg, True):
                    raise ValueError("unexpected entry")
                graphs = sorted((folder/"graphs").glob("*_validate_*.ir"),
                                key=lambda f: int(f.stem.split("_")[-1]))
                if not graphs or not e["calls"] or e["calls"][0]["python_calls"] != 1:
                    raise ValueError("missing first-forward graph or evidence")
                row.update(inputs=len(e["inputs"]))
                row.update(inspect_graph(graphs[0], row["inputs"]))
            except (OSError, KeyError, ValueError, AssertionError, IndexError) as exc:
                row["note"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    target = batch / "trace-ops1024.csv"
    paper30.write_csv(target, rows)
    print(target)
    for cfg in CONFIGS:
        print(cfg, dict(Counter(r["result"] for r in rows if r["config"] == cfg)))
    return any(r["result"] == "review" for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cases, old, missing = plan()
    if not missing:
        print("All 13 operators already audited.")
        return 0
    cmd = [sys.executable, str(paper30.SCRIPT), "fullgraph",
           "--device-id", str(args.device_id), "--timeout", str(args.timeout)]
    batch = args.resume
    if batch:
        saved = json.loads((batch/"manifest.json").read_text())
        if saved["jobs"] != [[w, c, "capture"] for w in missing for c in CONFIGS]:
            parser.error("resume requires the same operator batch")
        cmd.extend(["--resume", str(batch)])
    else:
        cmd.extend(["--cases", *missing, "--configs", *CONFIGS])
    if args.list:
        return subprocess.call([*cmd, "--list"])
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("Results: "):
                batch = Path(line.removeprefix("Results: ").strip())
    if batch is None:
        return proc.returncode or 1
    review = audit(batch, cases, old)
    return proc.returncode or int(review)


if __name__ == "__main__":
    sys.exit(main())
