"""Export portable evidence and recompute paired statistics without MindSpore."""
import argparse
import csv
import json
import math
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ("case", "mode", "level", "reverse")
BART = "bart-base"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        return
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(path):
    return json.loads(path.read_text())


def export(batch, dest):
    jobs = load(batch/"plan.json")
    details, steps, checks = [], [], []
    for i, job in enumerate(jobs):
        n = f"{i:02d}"
        d = batch / n
        if not (d/"exit").exists():
            raise ValueError(f"{n} has not finished")
        assert load(d/"job.json") == job
        log = (d/"run.log").read_text(errors="replace")
        signature = load(d/"signature.json")
        rc = int((d/"exit").read_text())
        error = ""
        if rc != 0:
            matches = re.findall(r"^(?:[\w.]*Error|[\w.]*Unsupported): .*", log, re.M)
            error = matches[-1][:260] if matches else f"exit {rc}"
            error = error.replace(str(d.resolve()), ".")
        if rc == 0 and re.search(r"^\[ERROR\] PI", log, re.M):
            error = "PI compiler error in log"
        if rc == 0:
            assert (d/"complete.json").exists()
        detail = dict(id=n, **job, **signature, exit=rc, error=error,
                      bart_warnings=log.count("BartModel is using SDPA attention"))
        details.append(detail)
        if (d/"steps.csv").exists():
            steps.extend(dict(id=n, **r) for r in read(d/"steps.csv"))
        if (d/"checks.json").exists():
            checks.extend(dict(id=n, **r) for r in load(d/"checks.json"))
    dest.mkdir(exist_ok=True)
    (dest/"environment.json").write_text(json.dumps(dict(batch=batch.name,
        npu=(batch/"npu.txt").read_text(), sources=load(batch/"sources.json")), indent=2)+"\n")
    # Check that the three BioGPT masks actually distinguish the reference
    # outputs. NumPy is only required during raw export, not offline analysis.
    refs = batch / "biogpt_reference"
    if refs.exists():
        import numpy as np
        from itertools import combinations
        deltas = []
        for x,y in combinations("ABC", 2):
            a,b = [np.load(refs/(k+".npy"), mmap_mode="r") for k in (x,y)]
            assert a.shape == b.shape and a.dtype == b.dtype
            delta = np.abs(a-b)
            assert np.isfinite(delta).all() and delta.max() > 0
            deltas.append(dict(left=x, right=y, elements=a.size,
                               changed=int(np.count_nonzero(delta)), max_abs=float(delta.max())))
        write(dest/"mask-deltas.csv", deltas)
    write(dest/"jobs.csv", details)
    write(dest/"steps.csv", steps)
    write(dest/"checks.csv", checks)


def value(x):
    return "" if x is None else round(x, 6)


def summarize(dest):
    jobs, steps, checks = [read(dest / f"{k}.csv") for k in ("jobs","steps","checks")]
    summary, transitions = [], []
    for case in {j["case"] for j in jobs}:
        assert len({j["digest"] for j in jobs if j["case"] == case}) == 1
    assert len({(j["version"], j["module"], j["device"], j["seed"]) for j in jobs}) == 1
    for j in jobs:
        n = j["id"]
        seq = [s for s in steps if s["id"] == n]
        chk = [s for s in checks if s["id"] == n]
        status = "error" if j["error"] else "mismatch" if any(c["ok"]!="True" for c in chk) else "ok"
        if status != "error":
            assert [int(s["step"]) for s in seq] == list(range(100))
            assert "".join(s["key"] for s in seq) == j["schedule"]
            replay = j["schedule"][:1 if j["case"] == BART else 10]
            assert "".join(c["key"] for c in chk)==j["schedule"][0]+j["schedule"][-1]+replay
        t = [float(s["ms"]) for s in seq]
        assert all(math.isfinite(x) and x > 0 for x in t)
        valid = status == "ok"
        stats = [t[0], st.mean(sorted(t[20:])[20:60]), sum(t), st.median(t[20:])] if valid else [None]*4
        summary.append(dict(id=n, **{k:j[k] for k in (*KEYS, "variant")}, status=status,
                      passed=sum(c["ok"]=="True" for c in chk), checked=len(chk),
                      exact=sum(c["exact"]=="True" for c in chk),
                      raw_dtype="/".join(sorted({s["raw_dtype"] for s in seq})),
                      first_ms=value(stats[0]), steady_ms=value(stats[1]), total_ms=value(stats[2]),
                      median_ms=value(stats[3])))
        if valid and j["case"] != BART:
            # Label transitions by original predicate, even on branchless versions.
            keys = j["schedule"]
            for path in ("A->other","other->A","A->A","other->other"):
                indices = [i for i in range(1,100) if "->".join(
                    "A" if k=="A" else "other" for k in keys[i-1:i+1]) == path]
                steady = [t[i] for i in indices if i>=20]
                transitions.append(dict(id=n, path=path, first_step=indices[0],
                    first_ms=t[indices[0]], steady_samples=len(steady),
                    median_ms=value(st.median(steady))))
    pairs = []
    for fixed in summary:
        if fixed["variant"] == "original":
            continue
        orig, = [s for s in summary if s["variant"]=="original" and
                 all(fixed[k]==s[k] for k in KEYS)]
        assert jobs[int(orig["id"])]["schedule"] == jobs[int(fixed["id"])]["schedule"]
        valid = orig["status"]==fixed["status"]=="ok"
        pairs.append(dict(original=orig["id"], modified=fixed["id"],
            **{k:fixed[k] for k in (*KEYS, "variant")},
            original_status=orig["status"], modified_status=fixed["status"],
            **{k+"_ratio":value(orig[k+"_ms"]/fixed[k+"_ms"] if valid else None)
               for k in ("first","steady","total")}))
    # Eager comparisons are restricted to identical schedules. They cannot
    # replace a missing original-JIT/modified-JIT pair.
    baselines = []
    for s in summary:
        if s["status"] != "ok" or s["mode"] == "eager":
            continue
        for ref in summary:
            if (ref["mode"] != "eager" or ref["status"] != "ok" or ref["case"] != s["case"]
                    or jobs[int(ref["id"])]["schedule"] != jobs[int(s["id"])]["schedule"]
                    or ref["variant"] not in ("original", s["variant"])):
                continue
            delta = s["first_ms"] - ref["first_ms"]
            saving = ref["steady_ms"] - s["steady_ms"]
            k = 0 if delta <= 0 else math.ceil(delta / saving) if saving > 0 else "inf"
            baselines.append(dict(eager=ref["id"], jit=s["id"], reference=ref["variant"],
                    case=s["case"], mode=s["mode"], level=s["level"], variant=s["variant"],
                    steady_ratio=value(ref["steady_ms"]/s["steady_ms"]),
                    cumulative_100_ratio=value(ref["total_ms"]/s["total_ms"]),
                    extra_first_ms=value(delta), saving_ms=value(saving), extra_calls=k))
    write(dest/"vs-eager.csv", baselines)
    write(dest/"summary.csv", summary)
    write(dest/"pairs.csv", pairs)
    write(dest/"transitions.csv", transitions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, help="export from a completed paired.py batch")
    parser.add_argument("--output", type=Path, default=HERE/"paired-results")
    args = parser.parse_args()
    if args.batch:
        export(args.batch, args.output)
    summarize(args.output)
