"""Reproduce default-mode failure evidence and budget comparisons for all models."""
import csv
import re
from pathlib import Path

from build_figures import BATCH, optimal_ranges, total, write_records

HERE = Path(__file__).resolve().parent
BUDGETS = (250, 500, 1000, 3000)


def failure(w, cfg):
    path = BATCH / w
    with (path / "failures.csv").open() as f:
        code = next(r["returncode"] for r in csv.DictReader(f) if r["config"] == cfg)
    log = (path / cfg / "run.log").read_text(errors="replace")
    if code == "124":
        message = "Timeout"
    else:
        message = re.findall(r"^\w*Error: .*", log, re.M)[-1]
        message = re.sub(r"In file .*?/mindone/mindone/", "In file mindone/", message)
    return dict(workload=w, config=cfg, returncode=code, evidence=message)


def compare(w, entries):
    baseline = entries["eager"]
    jit = {c:r for c,r in entries.items() if c != "eager"}
    finite = {c:r for c,r in jit.items() if r["steady_ms"] < baseline["steady_ms"]}
    fastest = min(finite, key=lambda c: finite[c]["steady_ms"], default="")
    k = min((int(r["estimated_extra_calls"]) for r in finite.values()), default=None)
    earliest = [c for c,r in finite.items() if int(r["estimated_extra_calls"]) == k]
    intervals = optimal_ranges(entries)
    out = dict(workload=w, completed=len(jit), faster=len(finite), fastest_profitable_jit=fastest,
               min_extra_calls=k, earliest_jit=" ".join(earliest),
               fastest_is_earliest=int(fastest in earliest) if finite else None,
               optimal_from=" ".join(f"{n}:{c}" for n,c in intervals))
    for n in BUDGETS:
        best = min((total(r,n) for r in jit.values()), default=None)
        out[f"best_jit_ratio_{n}"] = total(baseline,n)/best if best else None
    return out


def main():
    failures, models = [], {}
    with (HERE / "all-metrics.csv").open() as f:
        for r in csv.DictReader(f):
            w, c = r["workload"], r["config"]
            if r["status"] != "ok":
                failures.append(failure(w,c))
            elif not w.startswith(("ops/", "subgraph/")):
                for key in ("first_ms", "steady_ms"):
                    r[key] = float(r[key])
                models.setdefault(w, {})[c] = r
    assert len(failures) == 36 and len(models) == 69
    data = [compare(w, entries) for w,entries in models.items()]
    write_records("execution-failures.csv", failures)
    write_records("model-budgets.csv", data)


if __name__ == "__main__":
    main()
