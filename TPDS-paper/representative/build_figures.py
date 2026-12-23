"""Recompute 249 instances, the original 39-case archive and figures from saved step timings."""
import argparse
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
from paper_plots import (INK, line_grid, line_style, mode_name, motivation,
                         optimization_pairs, rates, save_column, switches)

matplotlib.rcParams["svg.hashsalt"] = "MindJITBench"
matplotlib.rcParams["savefig.dpi"] = 120

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
sys.path.insert(0, str(EXP))
from analyze import collect
from paper39 import ADDED

BATCH = EXP / "data/20261208_114721_746682"
ARCHIVE = {
    "Operators": [(f"ops/{name}/1024", label) for name, label in zip(
                  ("relu", "reduce_sum", "matmul", "batch_matmul", "conv2d", "gather", "transpose", "layer_norm", "softmax", "topk"),
                  ("ReLU","ReduceSum","MatMul","BatchMatMul","Conv2D","Gather","Transpose","LayerNorm","Softmax","TopK"), strict=True)],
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
for group, additions in ADDED.items():
    ARCHIVE[group].extend(additions)

# Keep the original timing index for replaying the archived capture manifests.
# The paper uses one dense matrix product and one gated FFN design.
CASES = {group: [(w, label) for w, label in cases
                 if w not in {"ops/batch_matmul/1024", "subgraph/geglu", "torchbench/resnext50_32x4d"}]
         for group, cases in ARCHIVE.items()}
CONFIGS = [f"{mode}_{level}" for mode in ("ast", "bytecode", "trace") for level in ("O0", "O1")]


def coverage_bars(rows, groups):
    data = {}
    for mode in ("eager", "ast", "bytecode", "trace"):
        counts = []
        for cases in groups.values():
            configs = ["eager"] if mode == "eager" else [mode + "_O0", mode + "_O1"]
            completed = [{case for case, _ in cases if rows[case, cfg]["status"] == "ok"}
                         for cfg in configs]
            assert completed[0] == completed[-1]
            counts.append((len(completed[0]), len(cases)))
        data[mode_name(mode)] = counts
    fig = rates(data)
    save_figure(fig, "coverage.svg")
    plt.close(fig)


def steady_bars(rows):
    fig, axes = plt.subplots(3, 1, figsize=(13.8, 7.6))
    fig.subplots_adjust(left=.10, right=.98, top=.91, bottom=.06, hspace=.58)
    palette = {"ast": "#236783", "bytecode": "#ac5c39", "trace": "#3c7966"}
    mode_names = {"ast": "AST", "bytecode": "Bytecode", "trace": "Trace"}
    handles = []
    for ax, (group, cases) in zip(axes, CASES.items()):
        assert len(cases) == 12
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
    fig.supylabel("Steady-state speedup $S_{w,c}$ (×)", x=.008, fontsize=10)
    save_figure(fig, "steady.svg")
    plt.close(fig)


def model_bars(rows, first=False):
    fig, ax = plt.subplots(figsize=(13.6, 3.8), layout="constrained")
    cases = CASES["Models"]
    centers = np.arange(len(cases))
    if first:
        ax.bar(centers - .375, [rows[case, "eager"]["first_ms"]/1000 for case, _ in cases],
               width=.11, color="#899397", label="PyNative")
    for j, cfg in enumerate(CONFIGS):
        values = [rows[case, cfg]["first_ms"]/1000 if first else rows[case, cfg].get("estimated_extra_calls", np.nan)
                  for case, _ in cases]
        color = ("#236783", "#ac5c39", "#3c7966")[j // 2]
        x = centers + (j - (2 if first else 2.5)) * .125
        if not first:
            ax.scatter(x[np.isnan(values)], [.035]*sum(np.isnan(values)), marker="x",
                       transform=ax.get_xaxis_transform(), color=color, s=22, linewidths=1.3, zorder=3)
        ax.bar(x, values, width=.11, edgecolor=color,
               facecolor="white" if j % 2 == 0 else color, hatch="////" if j % 2 == 0 else None,
               label=cfg.replace("ast", "AST").replace("bytecode", "Bytecode").replace("trace", "Trace").replace("_", "-"))
    ax.set_xticks(centers, [label for _, label in cases], fontsize=9)
    if first:
        ax.set_ylabel("First-call latency $F_{w,c}$ (s)")
    else:
        ax.set_yscale("log")
        ax.set_ylim(100, 20000)
        ax.set_yticks([100,300,1000,3000,10000], ["100","300","1k","3k","10k"])
        ax.set_ylabel("Break-even calls $K_{w,c}$")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3e5", linewidth=.6)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=7, fontsize=8, frameon=False)
    save_figure(fig, ("first-call.svg" if first else "break-even.svg"))
    plt.close(fig)


def write_records(name, records):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def common_models(rows):
    models = [w for w, c in rows if c == "eager" and not w.startswith(("ops/", "subgraph/"))]
    common = [w for w in models if all(rows[w, c]["status"] == "ok" for c in ["eager"] + CONFIGS)]
    winners = [w for w in common if all(rows[w, c]["steady_speedup"] > 1 for c in CONFIGS)]
    assert all(w in common for w, _ in CASES["Models"])
    records = []
    for cfg in CONFIGS:
        values = [rows[w, cfg]["steady_speedup"] for w in common]
        records.append(dict(config=cfg, models=len(models), common=len(common), all_faster=len(winners),
                            faster=sum(v > 1 for v in values), geomean=geometric_mean(values)))
    write_records("common-models.csv", records)
    selected = {w for w, _ in CASES["Models"]}
    write_records("model-coverage.csv", [
        dict(workload=w, selected=int(w in selected),
             faster_configs=sum(rows[w,c]["steady_speedup"]>1 for c in CONFIGS),
             **{c:rows[w,c]["steady_speedup"] for c in CONFIGS}) for w in common])
    summary = []
    for group,cases in CASES.items():
        paired = [w for w,_ in cases if all(rows[w,c]["status"]=="ok" for c in CONFIGS)]
        for cfg in CONFIGS:
            valid = [rows[w,cfg] for w,_ in cases if rows[w,cfg]["status"]=="ok"]
            summary.append(dict(group=group,config=cfg,planned=len(cases),completed=len(valid),
                                faster=sum(r["steady_speedup"]>1 for r in valid), common=len(paired),
                                geomean=geometric_mean(rows[w,cfg]["steady_speedup"] for w in paired)))
    write_records("level-summary.csv",summary)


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
    budgets = [250, 500, 1000, 3000]
    curve, axes = line_grid(operators=False)
    bars, ax = plt.subplots(figsize=(13, 3.4), layout="constrained")
    ranges, results = [], []
    for i, (case, name) in enumerate(cases):
        entries = {cfg: rows[case, cfg] for cfg in configs}
        panel = axes.flat[i]
        # The estimator is affine in N, so the endpoints give the exact segment.
        calls = np.array([1, 3000])
        for cfg in configs:
            style = line_style(mode_name(cfg), cfg[-2:])
            if cfg == "eager":
                style.update(lw=1.4, zorder=5)
            panel.plot(calls, total(entries[cfg], calls)/1000, **style)
        panel.set_title(name, fontsize=8, color=INK, weight="bold", pad=4)
        panel.set_ylim(bottom=0)
        intervals = optimal_ranges(entries)
        for k, (start, cfg) in enumerate(intervals):
            end = intervals[k+1][0] if k+1 < len(intervals) else None
            ranges.append(dict(workload=case, first_total=start, last_total=end-1 if end else "", config=cfg))
        for j, n in enumerate(budgets):
            best = min(CONFIGS, key=lambda c: total(entries[c], n))
            ratio = total(entries["eager"], n) / total(entries[best], n)
            results.append(dict(workload=case, total_calls=n, fastest_jit=best, predicted_speedup=ratio))
            ax.bar(i+(j-1.5)*.19, ratio, width=.175, color=["#acced9","#579bb1","#236783","#14364c"][j],
                   label=f"N = {n:,}" if i == 0 else None)
    write_records("configuration-ranges.csv", ranges)
    write_records("budget-speedups.csv", results)
    regions = switches(cases, ranges)
    save_column(regions, "configuration-ranges")
    plt.close(regions)
    ax.set_xticks(range(len(cases)), [name for _,name in cases], fontsize=8)
    ax.axhline(1, color="#343b40", linestyle="--", lw=1)
    ax.set_ylabel("Best JIT $\\widehat{R}_{w,c}(N)$ (×)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), ncol=4, frameon=False)
    ax.spines[["right","top"]].set_visible(False)
    for fig, stem in [(curve,"total-time"), (bars,"budget-speedups")]:
        save_figure(fig, f"{stem}.svg")
        plt.close(fig)


def save_figure(fig, name):
    path = HERE / "figs" / name
    fig.savefig(path, metadata={"Date":None})
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines())+"\n")


def export_metrics(rows, groups, filename):
    with (HERE / filename).open("w", newline="") as stream:
        fields = ["workload","config","status","first_ms","steady_ms","total_ms","steady_speedup","cumulative_speedup","extra_first_ms","saving_per_call_ms","estimated_extra_calls","estimated_total_calls"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for cases in groups.values():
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


def check_estimates(rows, groups):
    """Check fitted 100-call totals against measured cumulative times."""
    costs, errors = [], []
    for cfg in CONFIGS:
        models = []
        for group, cases in groups.items():
            for w, _ in cases:
                r = rows[w,cfg]
                if r["status"] != "ok":
                    continue
                assert r["extra_first_ms"] > 0
                if group == "Models":
                    models.append(r)
                errors.append(abs(total(r,100)/r["total_ms"]-1))
        finite = [r["estimated_extra_calls"] for r in models if "estimated_extra_calls" in r]
        standard = [r["steady_speedup"] for r in models if r["workload"] != "model/LLMs/qwen3"
                    and all(rows[r["workload"],c]["status"]=="ok" for c in CONFIGS)]
        costs.append(dict(config=cfg, completed=len(models), standard_common=len(standard),
                          standard_gm=geometric_mean(standard),
                          median_extra_ms=np.median([r["extra_first_ms"] for r in models]),
                          finite=len(finite), median_k=np.median(finite), min_k=min(finite), max_k=max(finite)))
    write_records("model-costs.csv", costs)
    print("Absolute relative error at 100 calls (median, p95):", np.percentile(errors, [50,95]))


def population(rows):
    sizes = [2**i for i in range(14)]
    groups = {
        "Operators": [(f"{w.rsplit('/',1)[0]}/{n}", f"{name} / {n}")
                      for w, name in CASES["Operators"] for n in sizes],
        "Subgraphs": CASES["Subgraphs"],
        "Models": [(w, w) for w,c in rows if c == "eager" and not w.startswith(("ops/", "subgraph/"))],
    }
    assert [len(g) for g in groups.values()] == [168, 12, 69]
    summary = []
    appendix = ["# MindJITBench 逐实例性能附表", "",
                "[返回论文](MindJITBench-zh.md) · [全部计时与回本估计](all-metrics.csv)", "",
                "各行给出 PyNative 稳态延迟 $`L_{w,p}`$（ms）和六种 JIT 的稳态加速比 $`S_{w,c}`$（×）。算子名后为规模参数。"
                "破折号表示未完成计时。配置按 AST、Bytecode、Trace 排列，每组先 O0 后 O1。", ""]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout="constrained")
    scale, panels = line_grid(operators=True)
    for ax, (group, cases) in zip(axes, groups.items()):
        common = [w for w,_ in cases if all(rows[w,c]["status"]=="ok" for c in CONFIGS)]
        appendix += [f"## {group} ({len(cases)})", "",
                     "| 实例 | PyNative | AST-O0 | AST-O1 | Bytecode-O0 | Bytecode-O1 | Trace-O0 | Trace-O1 |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for w,label in cases:
            values = [f"{rows[w,'eager']['steady_ms']:.4f}"]
            for c in CONFIGS:
                r = rows[w,c]
                values.append(f"{r['steady_speedup']:.4f}" if r["status"]=="ok" else "—")
            appendix.append("| "+label+" | "+" | ".join(values)+" |")
        appendix.append("")
        for j,c in enumerate(CONFIGS):
            valid = [rows[w,c] for w,_ in cases if rows[w,c]["status"]=="ok"]
            x = sorted(rows[w,c]["steady_speedup"] for w in common)
            summary.append(dict(group=group,config=c,planned=len(cases),completed=len(valid),
                                faster=sum(r["steady_speedup"]>1 for r in valid),
                                gm=geometric_mean(r["steady_speedup"] for r in valid),
                                common=len(x),common_gm=geometric_mean(x)))
            style = dict(color=("#236783","#ac5c39","#3c7966")[j//2], ls="--" if j%2==0 else "-",
                         label=("AST","Bytecode","Trace")[j//2]+"-"+c[-2:], lw=1.35, zorder=4-j%2)
            ax.step([0.001]+x+[5], [0]+list(np.arange(1,len(x)+1)/len(x))+[1], where="post", **style)
            if group == "Operators":
                for i,(w,label) in enumerate(CASES[group]):
                    panel = panels.flat[i]
                    panel.plot(range(14), [rows[w.rsplit("/",1)[0]+"/"+str(n),c]["steady_speedup"]
                                           for n in sizes], **line_style(mode_name(c), c[-2:]))
                    panel.set_title(label, fontsize=8, color=INK, weight="bold", pad=4)
        ax.set_title(f"{group} (n={len(x)})")
        ax.set_xscale("log")
        ax.axvline(1, color="0.4", ls=":")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Empirical CDF")
    fig.supxlabel("Steady-state speedup $S_{w,c}$ (×)")
    axes[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(.5,1.13), frameon=False, fontsize=9)
    for chart,name in [(fig,"cdf-common.svg"),(scale,"operator-sizes.svg")]:
        save_figure(chart,name)
        plt.close(chart)
    write_records("all-summary.csv",summary)
    (HERE/"Performance-appendix.md").write_text("\n".join(appendix))
    return groups


def single_column_figures():
    """Rebuild only Figs. 2, 9 and 16, without changing the source tables."""
    def read(name):
        with (HERE / name).open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    metrics = {(r["workload"], r["config"]): r for r in read("all-metrics.csv")}
    for stem, fig in (
        ("motivation", motivation(metrics)),
        ("optimization-pairs", optimization_pairs(read("optimization-pairs.csv"))),
        ("configuration-ranges", switches(CASES["Models"], read("configuration-ranges.csv"))),
    ):
        save_column(fig, stem)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-column", action="store_true",
                        help="only regenerate figures 2, 9 and 16 from CSVs (SVG and PDF)")
    if parser.parse_args().single_column:
        single_column_figures()
        sys.exit(0)
    rows = {(r["workload"], r["config"]): r for r in collect(BATCH)}
    assert [len(cases) for cases in CASES.values()] == [12, 12, 12]
    common_models(rows)
    export_metrics(rows, ARCHIVE, "metrics.csv")
    groups = population(rows)
    export_metrics(rows, groups, "all-metrics.csv")
    check_estimates(rows, groups)
    examples = motivation(rows)
    save_column(examples, "motivation")
    plt.close(examples)
    coverage_bars(rows, groups)
    steady_bars(rows)
    model_bars(rows, first=True)
    model_bars(rows)
    budget_figures(rows)
