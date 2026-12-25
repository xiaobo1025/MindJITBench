"""Render the two Section 4.3 figures from the archived CSV exports."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from analyze_profile6 import HERE, read
from paper_plots import DOUBLE, GRID, INK, mode_name

DEV = ("device_ms", "Device activity", "#215781")
GAP = ("gap_ms", "Inter-task gaps", "#e69b48")
PRE = ("pre_ms", "Before first task", "#94bde0")
POST = ("post_ms", "After last task", "#487065")

MODES = ["eager", "ast_O0", "ast_O1", "bytecode_O0", "bytecode_O1", "trace_O0", "trace_O1"]
PARTS = [PRE, DEV, GAP, POST]


DEVICE_MODELS = [
    ("resnet50", "ResNet-50"), ("mobilenet_v2", "MobileNetV2"),
    ("speech_transformer", "Speech Transformer"), ("torch_multimodal_clip", "Multimodal CLIP"),
]


def plot(name, models):
    scheduling = name == "device-scheduling"
    if scheduling:
        rows = [r for r in read(HERE / "device-scheduling-steps.csv") if r["selected"] == "1"]
    else:
        rows = [r for r in read(HERE / "profile3-selected.csv") if r["stage"] == "steady"]
    profiles = {(r["case"], r["config"]): r for r in rows}
    speeds = {(r["workload"], r["config"]): float(r["steady_speedup"])
              for r in read(HERE / "all-metrics.csv") if r["status"] == "ok"}
    fig, axes = plt.subplots(1, len(models), figsize=(8.15, 2.30) if scheduling else (DOUBLE, 2.45), sharey=True)
    if scheduling:
        fig.subplots_adjust(left=.101, right=.996, top=.765, bottom=.19, wspace=.065)
    else:
        fig.subplots_adjust(left=.119, right=.988, top=.775, bottom=.185, wspace=.105)
    levels = [0, 1.18, 2.18, 3.36, 4.36, 5.54, 6.54]
    labels = [mode_name(c) + ("-" + c.split("_")[1] if "_" in c else "") for c in MODES]
    axes[0].set_yticks(levels, labels)
    for ax, (model, title) in zip(axes, models):
        for y, cfg in zip(levels, MODES):
            key = ("torchbench/" + model, cfg)
            row = profiles[key]
            start = 0
            for field, _, color in PARTS:
                width = 100 * float(row[field]) / float(row["wall_ms"])
                ax.barh(y, width, left=start, height=.72, color=color)
                start += width
            assert abs(start - 100) < .001
            ax.text(103, y, f"{speeds[key]:.2f}×", va="center", fontsize=7.4, color=INK)
        ax.set_title(title, color=INK, weight="bold", fontsize=7.6 if scheduling else 8.5, pad=4)
        ax.set(xlim=(0, 132), ylim=(7.05, -.51))
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, labelsize=7.5, colors=INK)
    legend = [r"$T_{\mathrm{pre}}$", r"$T_{\mathrm{dev}}$", r"$T_{\mathrm{gap}}$", r"$T_{\mathrm{post}}$"] if scheduling else [s for _, s, _ in PARTS]
    fig.legend(handles=[Patch(color=c, label=label) for (_, _, c), label in zip(PARTS, legend)],
               loc="upper center", ncol=4, frameon=False, fontsize=9.5 if scheduling else 8,
               handlelength=1.2, labelcolor=INK, handletextpad=.4, columnspacing=2.2 if scheduling else 1.4,
               borderaxespad=.15 if scheduling else .5)
    fig.supxlabel("Share of step time (%)", fontsize=8.5, color=INK, y=.007)
    svg = HERE / "figs" / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    with mpl.rc_context({"svg.hashsalt": "jit-performance"}):
        plot("device-scheduling", DEVICE_MODELS)
        plot("runtime-overheads", [("alexnet", "AlexNet"), ("dcgan", "DCGAN"), ("hf_Bert", "BERT")])
