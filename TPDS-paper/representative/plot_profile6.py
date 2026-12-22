"""Render Figs. 9 and 10. Timeline shares and benchmark speedups have separate inputs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_profile6 import HERE, read
from paper_plots import DOUBLE, GRID, INK, mode_name

PARTS = [("pre_ms", "Before first task", "#94bde0"),
         ("device_ms", "Device activity", "#215781"),
         ("gap_ms", "Inter-task gaps", "#e69b48"),
         ("post_ms", "After last task", "#487065")]
MODELS = [("resnet50", "ResNet-50"), ("resnet152", "ResNet-152"),
          ("speech_transformer", "Speech Transformer")]
CONFIGS = ["eager", "ast_O1", "bytecode_O1", "trace_O1"]


def plot(prefix="profile6", models=MODELS):
    rows = {(r["case"], r["config"]): r for r in read(HERE/(prefix+"-selected.csv"))
            if r["stage"] == "steady"}
    speedups = {(r["workload"], r["config"]): float(r["steady_speedup"])
                for r in read(HERE/"all-metrics.csv") if r["status"] == "ok"}
    plt.rcParams["svg.hashsalt"] = "profile6"
    fig, axes = plt.subplots(1, len(models), figsize=(DOUBLE, 1.88), sharey=True)
    fig.subplots_adjust(left=.119, right=.984, bottom=.23, top=.715, wspace=.13)
    labels = ["PyNative"] + [f"{mode_name(cfg)}-O1" for cfg in CONFIGS[1:]]
    axes[0].set_yticks(range(len(labels)), labels)
    for ax, (model, label) in zip(axes, models, strict=True):
        for y, cfg in enumerate(CONFIGS):
            key = ("torchbench/" + model, cfg)
            row = rows[key]
            start = 0
            for field, name, color in PARTS:
                width = 100 * float(row[field]) / float(row["wall_ms"])
                ax.barh(y, width, left=start, height=.7, color=color, label=name if not y else None)
                start += width
            assert abs(start-100) < .001
            ax.text(104, y, f"{speedups[key]:.2f}×", va="center", fontsize=7, color=INK)
        ax.set_title(label, color=INK, weight="bold", fontsize=8.5, pad=4)
        ax.set_xlim(0, 133 if len(models) == 3 else 122)
        ax.set_ylim(len(labels)-.5, -.5)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.5, color=GRID)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, labelsize=7.5, colors=INK)
    fig.supxlabel("Share of timeline (%)", fontsize=8.5, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               fontsize=8, labelcolor=INK, handlelength=1.2, handletextpad=.4, columnspacing=1.4)
    target = HERE/"figs"/(prefix+"-models.svg")
    fig.savefig(target,metadata={"Date":None})
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
    return fig


if __name__=="__main__":
    plot()
