"""Recompute the paper's 18 paired cases and paper figures from saved step timings."""
import csv
import math
import sys
from itertools import combinations
from statistics import geometric_mean
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
sys.path.insert(0, str(EXP))
from analyze import collect

BATCH = EXP / "data/20261208_114721_746682"
CASES = {
    "Operators": [(f"ops/{name}/1024", name) for name in
                  ("relu", "reduce_sum", "matmul", "conv2d", "gather", "transpose")],
    "Subgraphs": [(f"subgraph/{name}", label) for name, label in (
        ("resnet_block", "ResNet block"), ("geglu", "GEGLU"), ("gqa", "GQA"),
        ("embedding_mixer", "Embedding mixer"), ("fanout_branch_fusion", "Fan-out"),
        ("moe_routed", "MoE branches"))],
    "Models": [("torchbench/resnet50", "ResNet-50"), ("torchbench/resnet152", "ResNet-152"),
               ("torchbench/phlippe_densenet", "DenseNet"), ("torchbench/mobilenet_v2", "MobileNetV2"),
               ("torchbench/speech_transformer", "Speech Transformer"),
               ("torchbench/torch_multimodal_clip", "Multimodal CLIP")],
}
CONFIGS = [f"{mode}_{level}" for mode in ("ast", "bytecode", "trace") for level in ("O0", "O1")]


def coverage_bars(rows):
    fig, ax = plt.subplots(figsize=(7.6, 2.75), layout="constrained")
    modes = ("eager", "ast", "bytecode", "trace")
    for j, (mode, color) in enumerate(zip(modes, ("#899397", "#236783", "#ac5c39", "#3c7966"))):
        counts = []
        for cases in CASES.values():
            configs = ["eager"] if mode == "eager" else [mode + "_O0", mode + "_O1"]
            completed = [{case for case, _ in cases if rows[case, cfg]["status"] == "ok"}
                         for cfg in configs]
            assert completed[0] == completed[-1]
            counts.append(len(completed[0]))
        bars = ax.bar(np.arange(3) + (j-1.5)*.18, counts, .15, color=color,
                      label=("PyNative", "AST", "Bytecode", "Trace")[j])
        ax.bar_label(bars, fontsize=8, padding=1)
    ax.set_xticks(range(3), CASES.keys())
    ax.set_ylim(0, 7)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_ylabel("Completed cases (of 6)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5,1), frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(HERE / "coverage.svg")
    plt.close(fig)


def steady_bars(rows):
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 6.8), sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.91, bottom=.06, hspace=.58)
    palette = {"ast": "#236783", "bytecode": "#ac5c39", "trace": "#3c7966"}
    mode_names = {"ast": "AST", "bytecode": "Bytecode", "trace": "Trace"}
    handles = []
    floor = 1 / 512
    for ax, (group, cases) in zip(axes, CASES.items()):
        for j, cfg in enumerate(CONFIGS):
            mode, level = cfg.split("_")
            color = palette[mode]
            style = dict(edgecolor=color, facecolor="white" if level == "O0" else color,
                         hatch="////" if level == "O0" else None, linewidth=.85)
            if ax is axes[0]:
                handles.append(Patch(**style, label=f"{mode_names[mode]}-{level}"))
            for i, (case, _) in enumerate(cases):
                x = i + (j // 2 - 1) * .265 + (j % 2 - .5) * .112
                row = rows[case, cfg]
                if row["status"] == "failed":
                    ax.plot(x, floor * 1.5, "x", color=color, markersize=4)
                else:
                    ax.bar(x, row["steady_speedup"] - floor, bottom=floor, width=.102, **style)
        ax.set_yscale("log", base=2)
        ax.set_ylim(floor, 6)
        ax.set_yticks([1/256, 1/64, 1/16, 1/4, 1, 4], ["1/256","1/64","1/16","1/4","1","4"])
        ax.set_xlim(-.52, len(cases) - .48)
        ax.set_xticks(range(len(cases)), [label for _, label in cases])
        ax.set_title(group, loc="left", fontsize=10, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e5", linewidth=.6)
        ax.axhline(1, color="#34424b", linestyle="--", linewidth=.9)
        ax.tick_params(length=0, labelsize=8)
        ax.spines[:].set_visible(False)
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=9)
    fig.supylabel("Steady-state speedup over PyNative (×, log scale)", x=.008, fontsize=10)
    fig.savefig(HERE / "steady.svg")
    plt.close(fig)


def phase_bars():
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.45), layout="constrained")
    phases = ("First call", "Calls 2–20", "Calls 21–100")
    colors = ("#24546d", "#d8aa64", "#75ada4")
    for ax, (case, name) in zip(axes, (CASES["Models"][0], CASES["Models"][-1])):
        for y, cfg in enumerate(["eager"] + CONFIGS):
            with (BATCH / case / cfg / "step_raw.csv").open() as f:
                steps = [float(row["duration_ms"])/1000 for row in csv.DictReader(f)]
            widths = (steps[0], sum(steps[1:20]), sum(steps[20:]))
            left = 0
            for width, color in zip(widths, colors):
                ax.barh(y, width, left=left, height=.63, color=color)
                left += width
            ax.annotate(f"{left:.1f}", (left,y), xytext=(3,0), textcoords="offset points", va="center", fontsize=8)
        ax.set_title(name, loc="left", weight="bold")
        ax.set_yticks(range(7), ["PyNative","AST-O0","AST-O1","Bytecode-O0","Bytecode-O1","Trace-O0","Trace-O1"])
        ax.invert_yaxis()
        ax.set_xlim(left=0, right=ax.get_xlim()[1]*1.12)
        ax.set_xlabel("Measured cumulative time (s)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e5e5", lw=.6)
    axes[0].legend(handles=[Patch(facecolor=c,label=l) for l,c in zip(phases,colors)],
                   bbox_to_anchor=(0,1.10),loc="lower left",ncol=3,frameon=False,fontsize=8)
    fig.savefig(HERE / "phase-cost.svg")
    plt.close(fig)


def break_even_bars(rows):
    fig, ax = plt.subplots(figsize=(9.5, 3.6), layout="constrained")
    cases = CASES["Models"]
    centers = np.arange(len(cases))
    for j, cfg in enumerate(CONFIGS):
        values = [rows[case, cfg]["estimated_extra_calls"] for case, _ in cases]
        color = ("#236783", "#ac5c39", "#3c7966")[j // 2]
        ax.bar(centers + (j - 2.5) * .13, values, width=.12, edgecolor=color,
               facecolor="white" if j % 2 == 0 else color, hatch="////" if j % 2 == 0 else None,
               label=cfg.replace("ast", "AST").replace("bytecode", "Bytecode").replace("trace", "Trace").replace("_", "-"))
    ax.set_xticks(centers, [label for _, label in cases])
    ax.set_ylabel("Estimated calls after the first")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3e5", linewidth=.6)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=6, fontsize=8, frameon=False)
    fig.savefig(HERE / "break-even.svg")
    plt.close(fig)


def write_records(name, records):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def common_models(rows):
    models = [w for w, c in rows if c == "eager" and not w.startswith(("ops/", "subgraph/"))]
    common = [w for w in models if all(rows[w, c]["status"] == "ok" for c in ["eager"] + CONFIGS)]
    winners = [w for w in common if all(rows[w, c]["steady_speedup"] > 1 for c in CONFIGS)]
    assert all(w in winners for w, _ in CASES["Models"])
    records = []
    for cfg in CONFIGS:
        values = [rows[w, cfg]["steady_speedup"] for w in common]
        records.append(dict(config=cfg, models=len(models), common=len(common), all_faster=len(winners),
                            faster=sum(v > 1 for v in values), geomean=geometric_mean(values)))
    write_records("common-models.csv", records)


def total(row, calls):
    return row["first_ms"] + (calls - 1) * row["steady_ms"]


def optimal_ranges(entries):
    # At integer budgets a winner can change only next to a pairwise intersection.
    starts = {1}
    for a, b in combinations(entries.values(), 2):
        diff = a["steady_ms"] - b["steady_ms"]
        if diff:
            crossing = 1 + (b["first_ms"] - a["first_ms"]) / diff
            if crossing >= 1:
                starts.update([math.floor(crossing), math.floor(crossing) + 1])
    intervals = []
    for n in sorted(starts):
        winner = min(entries, key=lambda c: total(entries[c], n))
        if not intervals or winner != intervals[-1][1]:
            intervals.append((n, winner))
    return intervals


def budget_figures(rows):
    cases = CASES["Models"]
    configs = ["eager"] + CONFIGS
    labels = ["PyNative", "AST-O0", "AST-O1", "Bytecode-O0", "Bytecode-O1", "Trace-O0", "Trace-O1"]
    colors = ["#899397", "#236783", "#236783", "#ac5c39", "#ac5c39", "#3c7966", "#3c7966"]
    budgets = [250, 500, 1000, 3000]
    curve, axes = plt.subplots(2, 3, figsize=(10, 5.1))
    curve.subplots_adjust(left=.08, right=.97, bottom=.13, top=.82, wspace=.27, hspace=.47)
    bars, ax = plt.subplots(figsize=(9.4, 3.1), layout="constrained")
    regions, reg = plt.subplots(figsize=(9.4, 3.3), layout="constrained")
    ranges, results = [], []
    for i, (case, name) in enumerate(cases):
        entries = {cfg: rows[case, cfg] for cfg in configs}
        panel = axes.flat[i]
        calls = np.arange(1, 3001)
        for j, cfg in enumerate(configs):
            panel.plot(calls, total(entries[cfg], calls)/1000, color=colors[j],
                       ls="--" if j % 2 else "-", lw=1.4, label=labels[j])
        panel.set_title(name, loc="left", fontsize=10, weight="bold")
        panel.set(xlim=(0, 3000), ylim=(0, None), xticks=[0,1000,2000,3000])
        panel.tick_params(labelsize=8)
        panel.grid(color="#e6eaed", linewidth=.6)
        intervals = optimal_ranges(entries)
        for k, (start, cfg) in enumerate(intervals):
            end = intervals[k+1][0] if k+1 < len(intervals) else None
            ranges.append(dict(workload=case, first_total=start, last_total=end-1 if end else "", config=cfg))
            j = configs.index(cfg)
            reg.barh(i, (end or 2001)-start, left=start, height=.68, color=colors[j],
                     edgecolor="white", hatch="////" if j % 2 else None)
            if start > 1:
                reg.text(start, i-.36, str(start), ha="center", va="bottom", fontsize=8)
        for j, n in enumerate(budgets):
            best = min(CONFIGS, key=lambda c: total(entries[c], n))
            ratio = total(entries["eager"], n) / total(entries[best], n)
            results.append(dict(workload=case, total_calls=n, fastest_jit=best, predicted_speedup=ratio))
            ax.bar(i+(j-1.5)*.19, ratio, width=.175, color=["#acced9","#579bb1","#236783","#14364c"][j],
                   label=f"{n:,} calls" if i == 0 else None)
    write_records("configuration-ranges.csv", ranges)
    write_records("budget-speedups.csv", results)
    curve.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=7, fontsize=8, frameon=False)
    curve.supylabel("Estimated total time (s)", fontsize=10)
    curve.supxlabel("Total forward calls", fontsize=10)
    ax.set_xticks(range(6), [name for _,name in cases], fontsize=8)
    ax.axhline(1, color="#343b40", linestyle="--", lw=1)
    ax.set_ylabel("Best JIT speedup over PyNative (×)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=4, frameon=False)
    reg.set_yticks(range(6), [name for _,name in cases])
    reg.set(xlim=(0,2000), ylim=(5.55,-.94), xlabel="Total forward calls")
    reg.legend(handles=[Patch(facecolor=colors[j], edgecolor="white", hatch="////" if j%2 else None,
                              label=labels[j]) for j in (0,1,2,6)],
               ncol=4, loc="lower center", bbox_to_anchor=(.5,1), frameon=False)
    for axis in [ax, reg, *axes.flat]:
        axis.spines[["right","top"]].set_visible(False)
    for fig, stem in [(curve,"total-time"), (bars,"budget-speedups"), (regions,"configuration-ranges")]:
        fig.savefig(HERE / f"{stem}.svg")
        plt.close(fig)


if __name__ == "__main__":
    rows = {(r["workload"], r["config"]): r for r in collect(BATCH)}
    common_models(rows)
    with (HERE / "metrics.csv").open("w", newline="") as stream:
        fields = ["workload","config","status","first_ms","steady_ms","total_ms","steady_speedup","cumulative_speedup","extra_first_ms","saving_per_call_ms","estimated_extra_calls","estimated_total_calls"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for cases in CASES.values():
            for case, label in cases:
                base = rows[case, "eager"]
                for cfg in ["eager"] + CONFIGS:
                    r = rows[case, cfg]
                    assert r["status"] in ("ok", "failed")
                    if r["status"] == "ok" and cfg != "eager":
                        cost = r["first_ms"] - base["first_ms"]
                        saving = base["steady_ms"] - r["steady_ms"]
                        r.update(extra_first_ms=cost, saving_per_call_ms=saving)
                        if cost > 0 and saving > 0:
                            r["estimated_extra_calls"] = math.ceil(cost/saving)
                            r["estimated_total_calls"] = 1 + r["estimated_extra_calls"]
                    writer.writerow(r)

    coverage_bars(rows)
    steady_bars(rows)
    phase_bars()
    break_even_bars(rows)
    budget_figures(rows)
