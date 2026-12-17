"""Recompute the paper's 30 paired cases and paper figures from saved step timings."""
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

matplotlib.rcParams["svg.hashsalt"] = "MindJITBench"
matplotlib.rcParams["savefig.dpi"] = 120

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
sys.path.insert(0, str(EXP))
from analyze import collect

BATCH = EXP / "data/20261208_114721_746682"
CASES = {
    "Operators": [(f"ops/{name}/1024", name) for name in
                  ("relu", "reduce_sum", "matmul", "batch_matmul", "conv2d", "gather", "transpose", "layer_norm", "softmax", "topk")],
    "Subgraphs": [(f"subgraph/{name}", label) for name, label in (
        ("resnet_block", "ResNet block"), ("geglu", "GEGLU"), ("gqa", "GQA"), ("mqa", "MQA"),
        ("falcon_block", "Falcon"), ("cbam_block", "CBAM"), ("darts_cell", "DARTS"),
        ("embedding_mixer", "Embedding mixer"), ("fanout_branch_fusion", "Fan-out"),
        ("moe_routed", "MoE branches"))],
    "Models": [("torchbench/resnet18", "ResNet-18"), ("torchbench/resnet50", "ResNet-50"), ("torchbench/resnet152", "ResNet-152"),
               ("torchbench/resnext50_32x4d", "ResNeXt-50"), ("torchbench/timm_regnet", "RegNet"),
               ("torchbench/timm_efficientnet", "EfficientNet"), ("torchbench/phlippe_densenet", "DenseNet"), ("torchbench/mobilenet_v2", "MobileNetV2"),
               ("torchbench/speech_transformer", "Speech TF"),
               ("torchbench/torch_multimodal_clip", "CLIP")],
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
    ax.set_ylim(0, 11.5)
    ax.set_yticks(range(0, 11, 2))
    ax.set_ylabel("Completed cases (of 10)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5,1), frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(HERE / "coverage.svg", metadata={"Date": None})
    plt.close(fig)


def steady_bars(rows):
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 7.3))
    fig.subplots_adjust(left=.10, right=.98, top=.91, bottom=.06, hspace=.58)
    palette = {"ast": "#236783", "bytecode": "#ac5c39", "trace": "#3c7966"}
    mode_names = {"ast": "AST", "bytecode": "Bytecode", "trace": "Trace"}
    handles = []
    for ax, (group, cases) in zip(axes, CASES.items()):
        floor = 0 if group == "Models" else 1 / 512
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
        if group == "Models":
            ax.set_ylim(0, 3.2)
            ax.set_yticks([0, 1, 2, 3])
        else:
            ax.set_yscale("log", base=2)
            ax.set_ylim(floor, 1.6)
            ax.set_yticks([1/256, 1/64, 1/16, 1/4, 1], ["1/256","1/64","1/16","1/4","1"])
        ax.set_xlim(-.52, len(cases) - .48)
        ax.set_xticks(range(len(cases)), [label for _, label in cases])
        ax.set_title(group + (" (linear)" if group == "Models" else " (log₂)"), loc="left", fontsize=10, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e5", linewidth=.6)
        ax.axhline(1, color="#34424b", linestyle="--", linewidth=.9)
        ax.tick_params(length=0, labelsize=8)
        ax.spines[:].set_visible(False)
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=9)
    fig.supylabel("Steady-state speedup over PyNative (×)", x=.008, fontsize=10)
    fig.savefig(HERE / "steady.svg", metadata={"Date": None})
    plt.close(fig)


def model_bars(rows, first=False):
    fig, ax = plt.subplots(figsize=(11.6, 3.8), layout="constrained")
    cases = CASES["Models"]
    centers = np.arange(len(cases))
    if first:
        ax.bar(centers - .375, [rows[case, "eager"]["first_ms"]/1000 for case, _ in cases],
               width=.11, color="#899397", label="PyNative")
    for j, cfg in enumerate(CONFIGS):
        values = [rows[case, cfg]["first_ms"]/1000 if first else rows[case, cfg]["estimated_extra_calls"]
                  for case, _ in cases]
        color = ("#236783", "#ac5c39", "#3c7966")[j // 2]
        ax.bar(centers + (j - (2 if first else 2.5)) * .125, values, width=.11, edgecolor=color,
               facecolor="white" if j % 2 == 0 else color, hatch="////" if j % 2 == 0 else None,
               label=cfg.replace("ast", "AST").replace("bytecode", "Bytecode").replace("trace", "Trace").replace("_", "-"))
    ax.set_xticks(centers, [label for _, label in cases], fontsize=9)
    if first:
        ax.set_ylabel("First-call latency (s)")
    else:
        ax.set_yscale("log")
        ax.set_ylim(100, 20000)
        ax.set_yticks([100,300,1000,3000,10000], ["100","300","1k","3k","10k"])
        ax.set_ylabel("Estimated calls after the first")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3e5", linewidth=.6)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=7, fontsize=8, frameon=False)
    fig.savefig(HERE / ("first-call.svg" if first else "break-even.svg"), metadata={"Date": None})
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
    curve, axes = plt.subplots(5, 2, figsize=(10, 10.8))
    curve.subplots_adjust(left=.09, right=.97, bottom=.06, top=.93, wspace=.18, hspace=.53)
    bars, ax = plt.subplots(figsize=(11, 3.3), layout="constrained")
    regions, reg = plt.subplots(figsize=(10, 5.6), layout="constrained")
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
            reg.barh(i, (end or 20001)-max(start, 100), left=max(start, 100), height=.68, color=colors[j],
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
    ax.set_xticks(range(len(cases)), [name for _,name in cases], fontsize=8)
    ax.axhline(1, color="#343b40", linestyle="--", lw=1)
    ax.set_ylabel("Best JIT speedup over PyNative (×)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=4, frameon=False)
    reg.set_yticks(range(len(cases)), [name for _,name in cases])
    reg.set_xscale("log")
    reg.set_xticks([100,200,500,1000,2000,5000,10000,20000],
                   ["100","200","500","1k","2k","5k","10k","20k"])
    reg.minorticks_off()
    reg.set(xlim=(100,20000), ylim=(len(cases)-.45,-.94), xlabel="Total forward calls")
    reg.legend(handles=[Patch(facecolor=colors[j], edgecolor="white", hatch="////" if j%2 else None,
                              label=labels[j]) for j in (0,1,2,6)],
               ncol=4, loc="lower center", bbox_to_anchor=(.5,1), frameon=False)
    for axis in [ax, reg, *axes.flat]:
        axis.spines[["right","top"]].set_visible(False)
    for fig, stem in [(curve,"total-time"), (bars,"budget-speedups"), (regions,"configuration-ranges")]:
        fig.savefig(HERE / f"{stem}.svg", metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    rows = {(r["workload"], r["config"]): r for r in collect(BATCH)}
    assert {len(cases) for cases in CASES.values()} == {10}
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
    model_bars(rows, first=True)
    model_bars(rows)
    budget_figures(rows)
