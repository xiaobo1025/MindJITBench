"""Rebuild the original capture batch and plot Fig. 5 including all 69 models. Does not run NPU workloads."""
import argparse
import csv
import json
import re
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"experiments"))
from paper39 import ADDED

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
    assert e["direct_op"] == case.startswith("ops/")
    assert result["status"] == row["status"] and main["status"] == row["main_status"]
    assert main["steady_speedup"] == row["main_speedup"]
    calls = e["calls"]
    ok = row["status"] == "ok"
    assert ok == (len(calls) == 3 and e["phase"] == "complete")
    irs = [f.read_text(errors="replace") for f in sorted((folder/"graphs").glob("[0-9][0-9]_execute_*.ir"))]
    assert len(irs) == int(row["execute_ir"])
    fallback = sum(len(re.findall("PyExecute|PyInterpret", ir)) for ir in irs)
    assert fallback == int(row["fallback_hits"])
    reuse = re.findall(r"JIT_CACHE_DEBUG.*?reuse=(\w+)", log)
    value_path = replay = ""
    if not ok:
        if row["phase"] in ("reference","prepare","inputs","setup_ir"):
            assert result["returncode"] != 0 and not calls and not irs
            outcome = "pre_jit_exit"
        elif mode == "trace":
            assert "Function Embedding" in log
            outcome = "embedding_error"
        elif "Trace loop control flow failed" in log:
            outcome = "loop_unsupported"
        else:
            assert "Reason: Unsupported function" in log
            outcome = "function_unsupported"
    else:
        assert irs and all("jit_level: "+level in ir for ir in irs)
        outcome = "success"
        if mode == "trace":
            value_path = all(trace_value_path(ir) for ir in irs)
            counts = [c["python_calls"] for c in calls]
            replay = reuse == ["False","True","True"] and counts == [1,0,0] and row["cache_reuse"]=="True"
            if "graph_reused" in row:
                assert str(replay) == row["graph_reused"]
            if not replay:
                outcome = "recaptured"
    return dict(case=case, config=cfg, batch=batch.name, outcome=outcome, phase=e["phase"], run_ok=int(ok),
                fullgraph_ok=int(ok) if mode!="trace" and outcome!="pre_jit_exit" else "",
                trace_reuse=replay, python_calls=row.get("python_calls",""), execute_ir=len(irs),
                trace_arg0_value_path=value_path, fallback_hits=fallback,
                main_status=main["status"],
                main_speedup=main["steady_speedup"])


def records():
    metrics = {(r["workload"],r["config"]):r for r in read(HERE/"metrics.csv") if r["config"]!="eager"}
    base = json.loads((BATCH/"manifest.json").read_text())
    assert base["fullgraph"] is True
    rows = {}
    batches = [BATCH, *(BATCH.parent/name for name in (
            "20261217_133939_011693_direct_ops", "20261217_135336_969616_direct_ops",
            "20261217_135425_855089_direct_ops", "20261218_121626_179481"))]
    retry = BATCH.parent/"20261218_123142_421106"
    extra = BATCH.parent/"20261218_130259_792728"
    added = {w for group in ADDED.values() for w, _ in group}
    batches.extend([retry, extra])
    for batch in batches:
        manifest = json.loads((batch/"manifest.json").read_text())
        common = lambda m: {k:v for k,v in m.items() if k not in ("jobs","hashes")}
        assert common(manifest) == common(base)
        allowed = {"experiments/paper30.py","experiments/workloads.py"} if batch.name=="20261218_121626_179481" else set()
        if batch == extra:
            allowed.update({"experiments/paper39.py", "TPDS-paper/representative/metrics.csv"})
            assert len(manifest["jobs"]) == 54
            assert {tuple(job) for job in manifest["jobs"]} == {
                (case,cfg,"capture") for case,cfg in metrics if case in added}
        if batch in (retry, extra):
            allowed.update({"experiments/paper30.py","experiments/workloads.py",
                            "experiments/profile_representative.py","experiments/paper_outputs.py"})
        if batch == retry:
            assert {tuple(job) for job in manifest["jobs"]} == {
                ("ops/"+name+"/1024","ast_O1","capture") for name in ("reduce_sum","transpose")}
        assert {k for k in manifest["hashes"].keys() | base["hashes"].keys()
                if manifest["hashes"].get(k)!=base["hashes"].get(k)} <= allowed
        raw = read(batch/"results.csv")
        assert manifest["jobs"] == [[r["case"],r["config"],r["stage"]] for r in raw]
        for r in raw:
            key = r["case"],r["config"]
            if key[0].startswith("ops/") and batch==BATCH:
                continue
            if key in rows:
                assert rows[key]["outcome"]=="pre_jit_exit"
            rows[key] = audit(r,metrics[key],batch)
    expected = {k for k in metrics if k[0] in added or
                not k[0].startswith("ops/") or not k[1].startswith("trace_")}
    assert len(expected)==214
    assert set(rows)==expected
    return [rows[k] for k in metrics if k in rows]


def summarize(rows):
    groups = []
    for cfg in dict.fromkeys(r["config"] for r in rows):
        planned = [r for r in rows if r["config"]==cfg]
        part = [r for r in planned if r["outcome"]!="pre_jit_exit"]
        trace = cfg.startswith("trace")
        n = sum(r["run_ok"] for r in part)
        item = dict(config=cfg, planned=len(planned), pre_jit_failed=len(planned)-len(part), tested=len(part), run_ok=n, fullgraph_ok="" if trace else n)
        for name in ("ops","subgraph","torchbench"):
            subset = [r for r in part if r["case"].startswith(name+"/")]
            item[name+"_tested"] = len(subset)
            item[name+"_run_ok"] = sum(r["run_ok"] for r in subset) if subset else ""
            item[name+"_reused"] = sum(r["trace_reuse"] is True for r in subset) if trace else ""
        reused = [r for r in part if r["trace_reuse"] is True]
        item["reused"] = len(reused) if trace else ""
        groups.append(item)
    return groups


def combined_summary():
    """Use archived non-model cases and the complete 69-model evidence exactly once."""
    def group_of(case):
        return case.split("/")[0] if case.startswith(("ops/", "subgraph/")) else "model"

    timing = {(r["workload"],r["config"]):r for r in read(HERE/"all-metrics.csv")}

    strict = [r for r in read(HERE/"capture-cases.csv") if group_of(r["case"]) != "model" and r["fullgraph_ok"]]
    trace = [dict(r, audit=r["result"]) for r in read(HERE/"trace-mindir.csv")
             if group_of(r["case"]) == "subgraph"]
    trace.extend(dict(r, audit=r["result"]) for r in read(HERE/"trace-ops1024.csv"))
    rows = strict + trace + read(HERE/"model-capture.csv")
    checks = {}
    summary = []
    for mode in ("ast", "bytecode", "trace"):
        for level in ("O0", "O1"):
            cfg = f"{mode}_{level}"
            part = [r for r in rows if r["config"] == cfg]
            outcomes = {r["case"]: r["audit"] if mode == "trace" else
                        ("pass" if r["fullgraph_ok"] == "1" else "failed") for r in part}
            assert len(outcomes) == len(part) == 95
            if checks:
                assert outcomes.keys() == checks["ast"].keys()
            if level == "O1":
                assert checks[mode] == outcomes
            checks[mode] = outcomes
            for group in ("ops", "subgraph", "model"):
                cases = [w for w in outcomes if group_of(w) == group]
                paired = [timing[w,cfg] for w in cases
                          if outcomes[w]=="pass" and timing[w,cfg]["status"]=="ok"]
                summary.append(dict(config=cfg, group=group, tested=len(cases),
                    passed=sum(outcomes[w]=="pass" for w in cases),
                    passed_and_timed=len(paired),
                    passed_and_faster=sum(float(r["steady_speedup"]) > 1 for r in paired),
                    strict_failed=sum(outcomes[w]=="failed" for w in cases) if mode!="trace" else "",
                    incomplete=sum(outcomes[w]=="incomplete" for w in cases) if mode=="trace" else "",
                    no_graph=sum(outcomes[w]=="no_graph" for w in cases) if mode=="trace" else ""))
    write("capture-overview.csv", summary)
    return {(r["config"],r["group"]):r for r in summary}


def plot():
    matplotlib.rcParams["svg.hashsalt"] = "paper-capture"
    rows = combined_summary()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.25), layout="constrained")
    for idx, mode, dx, label, color in [(0,"ast",-.21,"AST","#236783"),
            (0,"bytecode",.21,"Bytecode","#b25f38"), (1,"trace",0,"Trace","#337862")]:
        ax = axes[idx]
        data = [rows[mode+"_O0", g] for g in ("ops","subgraph","model")]
        bars = ax.bar([i+dx for i in range(3)], [100*r["passed"]/r["tested"] for r in data],
                      width=.37 if not idx else .48, color=color, label=label)
        ax.bar_label(bars, labels=[f"{r['passed']}/{r['tested']}" for r in data],
                     padding=3, fontsize=9)
    for ax,title in zip(axes,["(a) Strict full-graph execution", "(b) Forward MindIR audit"]):
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_xticks(range(3), ["Operator","Subgraph","Model"])
        ax.set_ylim(0,132)
        ax.set_yticks(range(0,101,25))
        ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce3e5",linewidth=.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_ylabel("Pass rate (%)")
    target = HERE/"figs/capture.svg"
    fig.savefig(target,metadata={"Date":None})
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="render using archived CSV")
    args = parser.parse_args()
    if not args.plot_only:
        rows = records()
        write("capture-cases.csv",rows)
        write("capture-summary.csv",summarize(rows))
    plot()
