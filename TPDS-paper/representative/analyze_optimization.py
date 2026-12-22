"""Rebuild Fig. 8 and the O0/O1 pairs with Python and matplotlib.

Pass --extract QWEN_BATCH RESNET_IR_BATCH to refresh the AST evidence.
ResNet-50 uses the archived profile6 steady traces and the paired IR dumps
from profile_representative.py --worker torchbench/resnet50 ast_O{0,1} ir
(one fresh working directory per job).

Pass --regression-batch BATCH for the ViT timeline evidence collected with
profile_representative.py --worker torchbench/timm_vision_transformer
bytecode_O{0,1} steady, one working directory per configuration.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median

from analyze_profile6 import BATCH as PROFILE6_BATCH, HERE, ns, parse, read, union, write

QWEN = "model/LLMs/qwen3"
RESNET = "torchbench/resnet50"
VIT = "torchbench/timm_vision_transformer"
MODES = ("AST", "Bytecode", "Trace")


def pairs():
    times = defaultdict(dict)
    for row in read(HERE / "all-metrics.csv"):
        if row["status"] == "ok":
            times[row["workload"]][row["config"]] = float(row["steady_ms"])
    results = []
    for name, t in times.items():
        group = {"ops": "Operators", "subgraph": "Subgraphs"}.get(name.split("/")[0], "Models")
        for mode in MODES:
            a, b = [t.get(f"{mode.lower()}_O{i}") for i in (0, 1)]
            assert (a is None) == (b is None)
            if a is None:
                continue
            results.append(dict(group=group, workload=name, frontend=mode,
                                O0_ms=a, O1_ms=b, delta_pct=100*(b/a-1),
                                O0_faster_than_eager=int(a<t["eager"]),
                                O1_faster_than_eager=int(b<t["eager"])))
    assert len(results) == 729
    for group in ("Operators", "Subgraphs", "Models", "All"):
        rows = [r for r in results if group == "All" or r["group"] == group]
        change = [r["delta_pct"] for r in rows]
        flips = sum(r["O0_faster_than_eager"] != r["O1_faster_than_eager"] for r in rows)
        print(group, len(rows), "pairs, median %", round(median(change), 3),
              "below -5%", sum(x < -5 for x in change),
              "within ±5%", sum(abs(x) <= 5 for x in change),
              "above +5%", sum(x > 5 for x in change), "flips", flips)
    write("optimization-pairs.csv", results)
    return results


def compare_frontends(rows):
    models = defaultdict(dict)
    for r in rows:
        if r["group"] == "Models":
            models[r["workload"]][r["frontend"]] = (r["O0_ms"], r["O1_ms"])
    common = {w: m for w, m in models.items() if len(m) == 3}
    assert len(common) == 56
    eager = {r["workload"]: float(r["steady_ms"]) for r in read(HERE / "all-metrics.csv")
             if r["config"] == "eager" and r["status"] == "ok"}

    def winner(latencies, level):
        best = min(t[level] for t in latencies.values())
        # Do not break exact ties by frontend iteration order.
        winners = [f for f, t in latencies.items() if t[level] == best]
        return "+".join(sorted(winners))

    for include_eager in (False, True):
        rankings = defaultdict(list)
        for workload, times in common.items():
            if include_eager:
                times = {**times, "PyNative": (eager[workload],) * 2}
            rankings[winner(times, 0), winner(times, 1)].append(workload)
        print("Fastest at O0 and O1", "including PyNative" if include_eager else "JIT only",
              "unchanged:", sum(len(ws) for (a, b), ws in rankings.items() if a == b))
        for pair, workloads in sorted(rankings.items()):
            print(pair, len(workloads), workloads if len(workloads) <= 2 else "")

    def ratio(times):
        return max(times) / min(times)

    for modes in (MODES, MODES[:2]):
        across = [[ratio([m[f][i] for f in modes]) for m in common.values()] for i in (0, 1)]
        within = [max(ratio(m[f]) for f in modes) for m in common.values()]
        print(modes, "median spreads at O0, O1:", *map(median, across),
              "median largest level spread:", median(within),
              "larger frontend spread at both levels:",
              sum(min(a, b) > c for a, b, c in zip(*across, within)))


def ir_counts(path):
    text = path.read_text()
    assert "# Total subgraphs: 1\n" in text
    nodes = re.findall(r"^  %(\d+)\([^\n]*?\) = (\w+)\((.*)$", text, re.M)
    types = Counter(op for _, op, _ in nodes)
    # Count actual dataflow edges, independent of whether other nodes intervene.
    silu = {i for i, op, _ in nodes if op == "PrimFunc_SiLU"}
    edges = sum(bool(silu.intersection(re.findall(r"%(\d+)\b", args.split(")")[0])))
                for _, op, args in nodes if op == "PrimFunc_Mul")
    if edges:
        types["edge:SiLU->Mul"] = edges
    return types


def steps(folder):
    trace, = folder.glob("profile/*/ASCEND_PROFILER_OUTPUT/trace_view.json")
    events = json.loads(trace.read_text())
    windows = {int(m[1]): (ns(e["ts"]), ns(e["dur"])) for e in events
               if e["ph"] == "X" and (m := re.fullmatch(r"Python::PythonObserved::ProfilerStep#(\d+)", e["name"]))}
    kernels = read(trace.parent / "kernel_details.csv")
    busy = {int(r["Step"]): ns(r["Computing"]) for r in read(trace.parent / "step_trace_time.csv")}
    assert windows.keys() == busy.keys()
    for step, (start, length) in sorted(windows.items()):
        tasks = [r for r in kernels if int(r["Step ID"]) == step]
        spans = [(ns(r["Start Time(us)"]), ns(r["Start Time(us)"])+ns(r["Duration(us)"])) for r in tasks]
        left, right = min(a for a,b in spans), max(b for a,b in spans)
        active = union(spans)
        assert start <= left <= right <= start+length
        # CSV task durations are rounded to nanoseconds. Use the interval union in Eq. (4).
        assert abs(busy[step] - active) <= len(tasks)
        yield Counter(r["Type"] for r in tasks), dict(step=step, tasks=len(tasks), wall_ms=length/1e6,
            pre_ms=(left-start)/1e6, device_ms=active/1e6, gap_ms=(right-left-active)/1e6,
            post_ms=(start+length-right)/1e6)


def extract(batches):
    counts, timings = [], []
    for case, batch in zip((QWEN, RESNET), batches, strict=True):
        profile = batch if case == QWEN else PROFILE6_BATCH
        inputs = []
        for cfg in ("ast_O0", "ast_O1"):
            folder = batch / case / cfg
            steady = profile / case / cfg / "steady"
            for stage in (folder / "ir", steady):
                entry = json.loads((stage / "entry.json").read_text())
                inputs.append((entry["forward"], entry["inputs"]))
            meta = dict(batch=batch.name, workload=case, config=cfg)
            for stage in ("validate", "graph_build"):
                path, = (folder / "ir/graphs").glob(f"*{stage}_*.ir")
                for op, n in sorted(ir_counts(path).items()):
                    counts.append(dict(**meta, source=path.name, op=op, count=n))
            meta["batch"] = profile.name
            profiles, records = zip(*steps(steady))
            assert len(records) == json.loads((profile/"manifest.json").read_text())["steady_active_steps"]
            assert all(p == profiles[0] for p in profiles)
            for op, n in sorted(profiles[0].items()):
                counts.append(dict(**meta, source="kernel_details.csv", op=op, count=n))
            timings.extend(dict(**meta, **r) for r in records)
        assert all(x == inputs[0] for x in inputs)
    write("optimization-ops.csv", counts)
    write("optimization-steps.csv", timings)


def extract_regression(batch):
    """Export the two ten-step traces used for the O1 slowdown case."""
    records, entries = [], []
    for level in ("O0", "O1"):
        cfg = f"bytecode_{level}"
        steady = batch / VIT / cfg / "steady"
        entry = json.loads((steady / "entry.json").read_text())
        entries.append((entry["forward"], entry["inputs"], entry["mindspore"]))
        rows = [r for r, _ in parse(VIT, cfg, "steady", batch)]
        assert len(rows) == 10 and sum(r["selected"] for r in rows) == 1
        assert all(r["outside"] == 0 and r["clipped_ns"] == 0 for r in rows)
        trace, = steady.glob("profile/*/ASCEND_PROFILER_OUTPUT/trace_view.json")
        launches = [(ns(e["ts"]), ns(e["ts"]) + ns(e["dur"]))
                    for e in json.loads(trace.read_text()) if e.get("ph") == "X"
                    and e["name"].startswith("Kernel::KernelLaunch::")]
        tasks = defaultdict(list)
        for task in read(trace.parent / "kernel_details.csv"):
            start = ns(task["Start Time(us)"])
            tasks[int(task["Step ID"])].append((start, start + ns(task["Duration(us)"])))
        for r in rows:
            # Only count host launches inside the device span and outside active tasks.
            active = tasks[r["step"]]
            left, right = min(a for a, b in active), max(b for a, b in active)
            host = [(max(a, left), min(b, right)) for a, b in launches if a < right and b > left]
            covered = union(active + host) - union(active)
            gap = right - left - union(active)
            assert 0 <= covered <= gap and gap == round(r["gap_ms"] * 1e6)
            keys = ("case", "config", "step", "selected", "tasks", "kernel_types",
                    "pre_ms", "device_ms", "gap_ms", "post_ms", "pi_run_count")
            records.append(dict(batch=batch.name, **{k: r[k] for k in keys},
                                gap_launch_overlap_ms=covered / 1e6))
    assert entries[0] == entries[1]
    write("optimization-regression.csv", records)


def summarize_regression():
    rows = read(HERE / "optimization-regression.csv")
    assert len({r["kernel_types"] for r in rows}) == 1
    groups = [[r for r in rows if r["config"] == cfg] for cfg in ("bytecode_O0", "bytecode_O1")]
    for group in groups:
        assert len(group) == 10
        print(VIT, group[0]["config"], "tasks", {r["tasks"] for r in group},
              "graph calls", {r["pi_run_count"] for r in group},
              "median gap/device", median(float(r["gap_ms"]) / float(r["device_ms"]) for r in group),
              "median launch overlap (%)", median(100 * float(r["gap_launch_overlap_ms"]) /
                                                  float(r["gap_ms"]) for r in group))
    for key in ("device_ms", "gap_ms"):
        a, b = [median(float(r[key]) for r in group) for group in groups]
        print(key, "change in median (%)", 100 * (b / a - 1))


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from paper_plots import DOUBLE, INK, GRID, MODES as COLORS

    matplotlib.rcParams["svg.hashsalt"] = "MindJITBench"
    fig = plt.figure(figsize=(DOUBLE, 2.7))
    ax = fig.add_axes([.115, .21, .594, .71])
    ax.set(xlim=(-36, 20), ylim=(-.5, 2.5))
    ax.axvspan(-5, 5, color="#eaf0f6", zorder=0)
    ax.axvline(0, color="#8293a4", lw=.7, ls="--")
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([-30,-20,-10,-5,0,5,10,20])
    ax.tick_params(length=0, colors=INK, labelsize=8)
    ax.set_xlabel("Change in steady-state latency from O0 to O1 (%)", fontsize=8, color=INK)
    columns = [.765, .86, .95]
    for x, label in zip(columns, ["< −5%", "±5%", "> +5%"]):
        fig.text(x, .925, label, ha="center", color=INK, fontsize=8, weight="bold")
    for x, label in [(-35, "Faster at O1"), (19, "Slower at O1")]:
        ax.text(x, 2.53, label, color=INK, fontsize=8, ha="left" if x<0 else "right")
    labels = {("AST", QWEN): "Qwen3", ("Bytecode", VIT): "ViT"}
    for i, mode in enumerate(MODES):
        selected = [r for r in rows if r["group"]=="Models" and r["frontend"]==mode]
        y = 2-i
        color = COLORS[mode]
        ax.text(-37, y+.12, mode, ha="right", va="center", color=color, weight="bold", fontsize=8)
        ax.text(-37, y-.18, f"n = {len(selected)}", ha="right", va="center", color=INK, fontsize=7)
        # Keep each x exact. Separate overlapping points vertically in display units.
        dots = []
        for row in sorted(selected, key=lambda r: r["delta_pct"]):
            x = row["delta_pct"]
            for j in range(60):
                dy = ((j+1)//2)*(-1 if j%2 else 1)*.053
                if all(((x-u)/.43)**2+((dy-v)/.053)**2 >= .999 for u,v in dots):
                    break
            assert abs(dy)<.48
            dots.append((x,dy))
            label = labels.get((mode, row["workload"]))
            if label:
                ax.text(x, y+.18, label, ha="center", fontsize=7, color=INK)
        ax.scatter([x for x,_ in dots], [y+v for _,v in dots], s=5, color=color, linewidths=0)
        counts = Counter(-1 if x < -5 else 1 if x > 5 else 0 for x,_ in dots)
        for col, band in zip(columns, (-1,0,1)):
            fig.text(col, .21+.71*(y+.5)/3, str(counts[band]), ha="center", va="center",
                     color=color if band==0 else INK, fontsize=9, weight="bold" if band==0 else "normal")
    for y in [-.5,.5,1.5,2.5]:
        ax.plot([-46,46],[y,y], color=GRID, lw=.55, clip_on=False)
    path = HERE / "figs/optimization-pairs.svg"
    fig.savefig(path, metadata={"Date":None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", nargs=2, type=Path, metavar=("QWEN_BATCH", "RESNET_IR_BATCH"))
    parser.add_argument("--regression-batch", type=Path)
    args = parser.parse_args()
    data = pairs()
    compare_frontends(data)
    if args.extract:
        extract(args.extract)
    if args.regression_batch:
        extract_regression(args.regression_batch)
    summarize_regression()
    plot(data)
