"""Offline audit of the 30-case capture batch. Does not run NPU workloads."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BATCH = HERE.parents[1] / "experiments/fullgraph/20261217_113012_324038"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace_value_path(ir):
    """Syntactic reachability in flat Trace IR. Exclude Depend's ordering operand."""
    assert "# Total subgraphs: 1\n" in ir
    refs = {}
    for line in ir.splitlines():
        node = re.match(r"  (%\d+)\(.*?\) = ([^(]+)\((.*)", line)
        if node:
            key, op, args = node.groups()
            if op == "Depend":
                args = args.split(",", 1)[0]
            elif op == "UpdateState":
                args = ""
            refs[key] = re.findall(r"%(?:para\d+_arg\d+|\d+)", args)
    todo = re.findall(r"^  Return\((%\d+)\)", ir, re.M)
    assert len(todo) == 1
    seen = set()
    while todo:
        v = todo.pop()
        if v not in seen:
            seen.add(v)
            todo.extend(refs.get(v, []))
    return "%para1_arg0" in seen


def audit(row, main, batch=BATCH):
    case, cfg = row["case"], row["config"]
    mode, level = cfg.split("_")
    folder = batch / row["directory"]
    e = json.loads((folder/"evidence.json").read_text())
    result = json.loads((folder/"result.json").read_text())
    log = (folder/"run.log").read_text(errors="replace")
    assert (e["case"], e["config"], e["phase"]) == (case, cfg, row["phase"])
    assert e["direct_op"] == (row["stage"] == "direct")
    assert result["status"] == row["status"] and main["status"] == row["main_status"]
    assert main["steady_speedup"] == row["main_speedup"]
    calls = e["calls"]
    ok = row["status"] == "ok"
    assert ok == (len(calls) == 3 and e["phase"] == "complete")
    numeric = ok and all(all(x["passed"] for x in c["comparison"]["leaves"]) for c in calls)
    changed = e["references_changed"]
    distinct = changed == [True]*3
    assert (str(numeric), str(distinct)) == (row["numerics"], row["sensitive"])
    irs = [f.read_text(errors="replace") for f in sorted((folder/"graphs").glob("[0-9][0-9]_execute_*.ir"))]
    assert len(irs) == int(row["execute_ir"])
    fallback = sum(len(re.findall("PyExecute|PyInterpret", ir)) for ir in irs)
    assert fallback == int(row["fallback_hits"])
    reuse = re.findall(r"JIT_CACHE_DEBUG.*?reuse=(\w+)", log)
    value_path = replay = ""
    if not ok:
        if row["phase"] == "reference":
            assert result["returncode"] in (-6, -11) and not calls
            outcome = "reference_abort"
        elif mode == "trace":
            assert "Function Embedding" in log
            outcome = "embedding_error"
        elif "Trace loop control flow failed" in log:
            outcome = "loop_unsupported"
        else:
            assert "Reason: Unsupported function" in log
            if case.startswith("ops/"):
                assert "return op(*values)" in log
            outcome = "function_unsupported"
    else:
        assert irs and all("jit_level: "+level in ir for ir in irs)
        outcome = "checked" if distinct else "weak_reference"
        if mode == "trace":
            value_path = all(trace_value_path(ir) for ir in irs)
            counts = [c["python_calls"] for c in calls]
            replay = reuse == ["False","True","True"] and counts == [1,0,0] and row["cache_reuse"]=="True"
            assert str(replay and numeric and distinct) == row["replay_check"]
            if not replay:
                outcome = "recaptured"
            elif not numeric:
                outcome = "replay_mismatch"
        else:
            assert numeric
    errors = [max(x["max_abs"] for x in c["comparison"]["leaves"] if "max_abs" in x)
              for c in calls]
    return dict(case=case, config=cfg, batch=batch.name, outcome=outcome, phase=e["phase"], run_ok=int(ok),
                numeric_ok=int(numeric) if ok else "", distinct_pairs=sum(changed) if changed else "",
                trace_reuse=replay, python_calls=row.get("python_calls",""), execute_ir=len(irs),
                trace_arg0_value_path=value_path, fallback_hits=fallback,
                max_abs_x0_x1_x2=" / ".join(map(str, errors)), main_status=main["status"],
                main_speedup=main["steady_speedup"])


def controls(rows, metrics):
    """Fill only pre-JIT gaps. Keep direct calls outside the main matrix."""
    by_key = {(r["case"],r["config"]):r for r in rows}
    def load(batch, stage):
        manifest = json.loads((batch/"manifest.json").read_text())
        base = json.loads((BATCH/"manifest.json").read_text())
        assert {k:v for k,v in manifest.items() if k!="jobs"} == {k:v for k,v in base.items() if k!="jobs"}
        raw = read(batch/"results.csv")
        assert manifest["jobs"] == [[r["case"], r["config"], stage] for r in raw]
        for r in raw:
            key = r["case"],r["config"]
            assert r["stage"] == stage
            yield key, audit(r, metrics[key], batch), batch/r["directory"]

    for name in ("20261217_133801_808417","20261217_133851_738601"):
        for key, retry, _ in load(BATCH.parent/name, "capture"):
            assert by_key[key]["outcome"] == "reference_abort"
            assert retry["phase"] == "forward_0"
            by_key[key] = retry

    pairs = []
    direct_runs = {key: (record, folder) for key, record, folder in
                   load(BATCH.parent/"20261217_133939_011693_direct_ops", "direct")}
    for name in ("20261217_135336_969616_direct_ops", "20261217_135425_855089_direct_ops"):
        for key, retry, folder in load(BATCH.parent/name, "direct"):
            assert direct_runs[key][0]["outcome"] == "reference_abort"
            assert retry["phase"] != "reference"
            direct_runs[key] = retry, folder
    for key, (direct, folder) in direct_runs.items():
        wrapped = by_key[key]
        ref_folder = BATCH.parent / wrapped["batch"] / key[0] / key[1] / "capture"
        e = json.loads((folder/"evidence.json").read_text())
        ref = json.loads((ref_folder/"evidence.json").read_text())
        assert e["inputs"] == ref["inputs"] and e["forward"] != ref["forward"]
        assert wrapped["outcome"] == "function_unsupported"
        op = ""
        if direct["run_ok"]:
            assert direct["execute_ir"] == 1 and not direct["fallback_hits"]
            ir = next((folder/"graphs").glob("[0-9][0-9]_execute_*.ir")).read_text()
            op = re.search(r" = (PrimFunc_\w+)\(",ir)[1]
        pairs.append(dict(case=key[0], config=key[1], wrapped_batch=wrapped["batch"],
            wrapped=wrapped["outcome"], direct_batch=direct["batch"], direct=direct["outcome"],
            direct_rc=json.loads((folder/"result.json").read_text())["returncode"],
            direct_phase=direct["phase"], direct_ir_op=op,
            direct_max_abs=direct["max_abs_x0_x1_x2"], direct_distinct_pairs=direct["distinct_pairs"]))
    assert len(pairs)==len({(r["case"],r["config"]) for r in pairs})==20
    write("bytecode-entry.csv",pairs)
    return list(by_key.values())


def plot(groups):
    matplotlib.rcParams["svg.hashsalt"] = "paper30-capture"
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.25), layout="constrained",
                             gridspec_kw={"width_ratios":[3.6,2,3.9]})
    for level in ("O0","O1"):
        counts = []
        for mode in ("ast","bytecode","trace"):
            c = groups[mode+"_"+level]
            counts.extend([c["run_ok"],c["checked"]] if mode != "trace" else
                          [c["run_ok"],c["reused"],c["reused_numeric"],c["checked"]])
        if level == "O0":
            first = counts
        else:
            assert counts == first
    for ax, title, labels, values, colors in [
        (axes[0], "(a) Strict capture", ["Run","Checked","Run","Checked"], first[:4],
         ["#236783"]*2 + ["#ac5c39"]*2),
        (axes[2], "(c) Trace replay", ["Run","Cache hit","Consistent","Checked"], first[4:],
         ["#337862"]*4)]:
        x = np.array([0,1,2.5,3.5]) if ax is axes[0] else np.arange(4)
        bars = ax.bar(x, values, width=.66, color=colors)
        ax.bar_label(bars, padding=2, fontsize=10)
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e5", linewidth=.6)
        ax.set_ylim(0,35)
        ax.set_yticks([0,10,20,30])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Cases (of 30)")
    for x, name, color in [(.5,"AST","#236783"), (3,"Bytecode","#ac5c39")]:
        axes[0].text(x, -.14, name, transform=axes[0].get_xaxis_transform(),
                     color=color, ha="center", weight="bold")
    pairs = [r for r in read(HERE/"bytecode-entry.csv") if r["direct"]!="reference_abort"]
    ax = axes[1]
    heights = [sum(r[k]=="checked" for r in pairs) for k in ("wrapped","direct")]
    bars = ax.bar([0,1], heights, width=.6, color=["#e5b597","#ac5c39"])
    ax.bar_label(bars, padding=2, fontsize=10)
    ax.set_xticks([0,1], ["Wrapped","Direct"], fontsize=9)
    ax.set_title("(b) Bytecode ops", loc="left", weight="bold", fontsize=11)
    ax.set_ylabel("Passed pairs (of 20)")
    ax.set_ylim(0,24)
    ax.set_yticks([0,5,10,15,20])
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce3e5",linewidth=.6)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.savefig(HERE/"capture.svg", metadata={"Date": None})
    plt.close(fig)


def main():
    metrics = {(r["workload"],r["config"]):r for r in read(HERE/"metrics.csv") if r["config"]!="eager"}
    raw = read(BATCH/"results.csv")
    jobs = json.loads((BATCH/"manifest.json").read_text())["jobs"]
    assert len(raw) == len(metrics) == 180
    assert jobs == [[r["case"],r["config"],"capture"] for r in raw]
    assert set(metrics) == {(r["case"],r["config"]) for r in raw}
    rows = [audit(r,metrics[r["case"],r["config"]]) for r in raw]
    rows = controls(rows, metrics)
    groups = {}
    for cfg in dict.fromkeys(r["config"] for r in rows):
        part = [r for r in rows if r["config"]==cfg]
        counts = Counter(r["outcome"] for r in part)
        trace = cfg.startswith("trace")
        groups[cfg] = dict(config=cfg, planned=len(part), reference_abort=counts["reference_abort"],
            run_ok=sum(r["run_ok"] for r in part), numeric_ok=sum(r["numeric_ok"]==1 for r in part),
            reused=sum(r["trace_reuse"] is True for r in part) if trace else "",
            reused_numeric=sum(r["trace_reuse"] is True and r["numeric_ok"]==1 for r in part) if trace else "",
            checked=counts["checked"], checked_main_faster=sum(
                r["outcome"]=="checked" and float(r["main_speedup"])>1 for r in part))
        print(cfg,counts)
    # Test the stale-output hypothesis independently from the observed maxima.
    x = np.random.default_rng(1024).standard_normal((1024,16)).astype("f")
    expected = [0.0] + [float(np.abs(x.T.astype(float) -
                (x+.25*np.random.default_rng(1700+i).standard_normal(x.shape)).astype("f").T).max())
                for i in (1,2)]
    for r in rows:
        if r["outcome"]=="replay_mismatch":
            assert r["case"]=="ops/transpose/1024" and not r["trace_arg0_value_path"]
            assert [float(v) for v in r["max_abs_x0_x1_x2"].split(" / ")] == expected
    write("capture-cases.csv",rows)
    write("capture-summary.csv",list(groups.values()))
    plot(groups)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="render using archived CSV")
    if parser.parse_args().plot_only:
        plot({r["config"]: {k: int(v) for k,v in r.items() if k != "config" and v}
              for r in read(HERE/"capture-summary.csv")})
    else:
        main()
