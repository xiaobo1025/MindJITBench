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

# Each pair shares a time axis. Other panels have independent scales.
SCHEDULING = [
    ("speech_transformer", "Speech Transformer", "eager", "ast_O1", 15),
    ("hf_Bert", "BERT", "eager", "ast_O1", 30),
    ("resnet50", "ResNet-50", "eager", "ast_O1", 45),
    ("dcgan", "DCGAN", "eager", "ast_O1", 3.6),
]
OVERHEADS = [
    ("alexnet", "AlexNet", "eager", "ast_O1", 2.4),
    ("dcgan", "DCGAN", "ast_O1", "bytecode_O1", 3.6),
    ("hf_Bert", "BERT", "ast_O1", "trace_O1", 90),
    ("speech_transformer", "Speech Transformer", "ast_O1", "trace_O1", 12),
]


def plot(name, panels, parts):
    profiles = {(r["case"], r["config"]): r for prefix in ("profile3", "profile6")
                for r in read(HERE / f"{prefix}-selected.csv") if r["stage"] == "steady"}
    speeds = {(r["workload"], r["config"]): float(r["steady_speedup"])
              for r in read(HERE / "all-metrics.csv") if r["status"] == "ok"}
    fig = plt.figure(figsize=(DOUBLE, 2.12))
    for j, (case, title, ref, cfg, limit) in enumerate(panels):
        x, y = .5 * (j % 2), .59 - .425 * (j // 2)
        ax = fig.add_axes([x + .103, y, .239, .181])
        ax.set(xlim=(0, limit), ylim=(1.47, -.47))
        ax.set_xticks([i * limit / 3 for i in range(4)], [f"{i * limit / 3:g}" for i in range(4)])
        ax.set_yticks([0, 1], [mode_name(c) + ("" if c == "eager" else "-O1") for c in (ref, cfg)])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.tick_params(length=0, pad=2, labelsize=7.5, colors=INK)
        ax.text(0, 1.13, f"({chr(97+j)}) {title}", transform=ax.transAxes, color=INK,
                fontsize=8.1, weight="bold", va="bottom")
        heading = "Tasks" if parts[0] == DEV else "Step"
        for pos, label in [(1.15, heading), (1.44, "Speedup")]:
            ax.text(pos, 1.13, label, transform=ax.transAxes, color=INK, ha="center",
                    va="bottom", fontsize=7.5)
        for i, c in enumerate((ref, cfg)):
            key = ("torchbench/" + case, c)
            row = profiles[key]
            total = 0
            for field, _, color in parts:
                width = float(row[field])
                ax.barh(i, width, left=total, color=color, height=.64)
                total += width
            assert total < limit
            value = row["tasks"] if parts[0] == DEV else f"{total:.2f}"
            for pos, label in [(1.15, value), (1.44, f"{speeds[key]:.3f}×")]:
                ax.text(pos, i, label, transform=ax.get_yaxis_transform(), color=INK,
                        ha="center", va="center", fontsize=7.5)
    fig.legend(handles=[Patch(color=c, label=s) for _, s, c in parts],
               loc="upper center", ncol=len(parts), frameon=False, fontsize=8,
               handlelength=1.3, labelcolor=INK, handletextpad=.4, borderaxespad=.05)
    fig.supxlabel("Time (ms)", fontsize=8, color=INK, y=.002)
    svg = HERE / "figs" / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(HERE.parent / "latex" / "figs" / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    with mpl.rc_context({"svg.hashsalt": "jit-performance", "pdf.fonttype": 42}):
        plot("device-scheduling", SCHEDULING, [DEV, GAP])
        plot("runtime-overheads", OVERHEADS, [PRE, DEV, GAP, POST])
