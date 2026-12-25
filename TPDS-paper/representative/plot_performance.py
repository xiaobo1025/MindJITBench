"""Render the two Section 4.3 figures from the archived CSV exports."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from analyze_profile6 import HERE, read
from paper_plots import GRID, INK, mode_name

MODES = ["eager", "ast_O0", "ast_O1", "bytecode_O0", "bytecode_O1", "trace_O0", "trace_O1"]
PARTS = [
    ("pre_ms", r"$T_{\mathrm{pre}}$", "#94bde0"),
    ("device_ms", r"$T_{\mathrm{dev}}$", "#215781"),
    ("gap_ms", r"$T_{\mathrm{gap}}$", "#e69b48"),
    ("post_ms", r"$T_{\mathrm{post}}$", "#487065"),
]


DEVICE_MODELS = [
    ("resnet50", "ResNet-50"), ("mobilenet_v2", "MobileNetV2"),
    ("speech_transformer", "Speech Transformer"), ("torch_multimodal_clip", "Multimodal CLIP"),
]


OVERHEAD_MODELS = [
    ("alexnet", "AlexNet"), ("dcgan", "DCGAN"),
    ("hf_Bert", "BERT"), ("pytorch_stargan", "StarGAN"),
]


def plot(name, models):
    if name == "device-scheduling":
        rows = [r for r in read(HERE / "device-scheduling-steps.csv") if r["selected"] == "1"]
    else:
        rows = [r for src in ("profile3-steps.csv", "stargan-steps.csv")
                for r in read(HERE / src) if r["stage"] == "steady" and r["selected"] == "1"]
    profiles = {(r["case"], r["config"]): r for r in rows}
    speeds = {(r["workload"], r["config"]): float(r["steady_speedup"])
              for r in read(HERE / "all-metrics.csv") if r["status"] == "ok"}
    fig, axes = plt.subplots(1, len(models), figsize=(8.15, 2.30), sharey=True)
    fig.subplots_adjust(left=.101, right=.996, top=.765, bottom=.19, wspace=.065)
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
        ax.set_title(title, color=INK, weight="bold", fontsize=7.6, pad=4)
        ax.set(xlim=(0, 132), ylim=(7.05, -.51))
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, labelsize=7.5, colors=INK)
    fig.legend(handles=[Patch(color=c, label=label) for _, label, c in PARTS],
               loc="upper center", ncol=4, frameon=False, fontsize=9.5,
               handlelength=1.2, labelcolor=INK, handletextpad=.4, columnspacing=2.2,
               borderaxespad=.15)
    fig.supxlabel("Share of step time (%)", fontsize=8.5, color=INK, y=.007)
    svg = HERE / "figs" / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    with mpl.rc_context({"svg.hashsalt": "jit-performance"}):
        plot("device-scheduling", DEVICE_MODELS)
        plot("runtime-overheads", OVERHEAD_MODELS)
