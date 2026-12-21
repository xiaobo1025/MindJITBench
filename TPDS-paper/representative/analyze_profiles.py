"""Rebuild Fig. 5 and its step-level evidence for the three paired 910B2 cases."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
sys.path.insert(0, str(EXP))
from summarize_validation import profile_steps

BATCH = EXP / "profiling/20261211_112408_261919"
CASES = [
    ("subgraph/geglu", "GEGLU", "bytecode_O1"),
    ("subgraph/resnet_block", "ResNet block", "ast_O1"),
    ("torchbench/resnet50", "ResNet-50", "ast_O1"),
]
PARTS = {"pre_ms": "Before first task", "device_union_ms": "Kernel union",
         "gap_ms": "Between tasks", "post_ms": "After last task"}


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.45))
    fig.subplots_adjust(left=.09, right=.98, bottom=.39, top=.82, wspace=.85)
    manifest = json.loads((BATCH / "manifest.json").read_text())
    start = manifest["profiler_warmup"]
    expected_steps = list(range(start, start + manifest["steady_active_steps"]))
    records = []
    for ax, (case, label, jit) in zip(axes, CASES):
        for y, cfg in enumerate(("eager", jit)):
            root = BATCH / case / cfg
            if cfg != "eager":
                assert json.loads((root/"steady/numerics.json").read_text())["passed"]
            with (root/"timing/step_raw.csv").open() as stream:
                times = [float(row["duration_ms"]) for row in csv.DictReader(stream)]
            assert len(times) == 100
            clean_ms = mean(sorted(times[20:])[20:60])
            folder = root / "steady"
            steps = profile_steps(folder)
            assert [s["step"] for s in steps] == expected_steps
            kernel_file, = folder.rglob("ASCEND_PROFILER_OUTPUT/kernel_details.csv")
            with kernel_file.open() as stream:
                kernels = list(csv.DictReader(stream))
            for s in steps:
                types = Counter(row["Type"] for row in kernels if int(row["Step ID"]) == s["step"])
                assert sum(types.values()) == s["tasks"]
                assert abs(sum(s[k] for k in PARTS) - s["wall_ms"]) < .001
                records.append(dict(case=case, config=cfg, clean_steady_ms=clean_ms,
                                    clean_first_ms=times[0], **s, kernel_types=json.dumps(types)))
            left = 0
            for (key, name), color in zip(PARTS.items(), ("#305675","#2f8b80","#e2ad69","#93a2ae")):
                width = mean(s[key] for s in steps)
                ax.barh(y, width, left=left, height=.52, color=color, label=name if y==0 else None)
                left += width
            ax.annotate(f"{left:.2f}", (left, y), xytext=(3,0), textcoords="offset points", va="center", fontsize=8)
        ax.set_title(label, loc="left", weight="bold", fontsize=11)
        ax.set_yticks([0,1], ["PyNative", jit.replace("_","-").replace("ast","AST").replace("bytecode","BC")])
        ax.set_ylim(1.55,-.55)
        ax.set_xlim(0,ax.get_xlim()[1]*1.2)
        ax.set_xlabel("Profiled step (ms)", fontsize=9)
        ax.tick_params(length=0, labelsize=8)
        ax.spines[:].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.savefig(HERE/"figs/profile-breakdown.svg")
    plt.close(fig)
    with (HERE/"profile-steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
