"""Render Figs. 9 and 10 from checked CSVs without an Ascend device."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from analyze_profile6 import HERE, read
from paper_plots import DOUBLE, GRID, INK, mode_name

PARTS = [("pre_ms", r"Before first task $T_{\mathrm{pre}}$", "#94bde0"),
         ("device_ms", r"Device activity $T_{\mathrm{dev}}$", "#215781"),
         ("gap_ms", r"Inter-task gaps $T_{\mathrm{gap}}$", "#e69b48"),
         ("post_ms", r"After last task $T_{\mathrm{post}}$", "#487065")]
MODELS = [("resnet50", "ResNet-50"), ("resnet152", "ResNet-152"),
          ("speech_transformer", "Speech Transformer")]
CONFIGS = ["eager", "ast_O0", "ast_O1", "bytecode_O0", "bytecode_O1", "trace_O0", "trace_O1"]


def plot(prefix="profile6", models=MODELS):
    rows = {(r["case"].split("/")[1],r["config"]):r
            for r in read(HERE/(prefix+"-selected.csv")) if r["stage"]=="steady"}
    plt.rcParams["svg.hashsalt"] = "profile6"
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.22), sharey=True)
    fig.subplots_adjust(left=.119, right=.986, bottom=.195, top=.752, wspace=.13)
    positions = [0, 1.34, 2.34, 3.68, 4.68, 6.02, 7.02]
    labels = ["PyNative"] + [f"{mode_name(cfg)}-{cfg[-2:]}" for cfg in CONFIGS[1:]]
    axes[0].set_yticks(positions, labels)
    for ax, (model, label) in zip(axes, models, strict=True):
        for y, cfg in zip(positions, CONFIGS, strict=True):
            row = rows[model,cfg]
            start = 0
            for key, name, color in PARTS:
                width = float(row[key])
                ax.barh(y, width, left=start, height=.78, color=color, label=name if not y else None)
                start += width
            ax.annotate(f"{start:.2f}", (start,y), xytext=(2,0), textcoords="offset points",
                        va="center", fontsize=7, color=INK)
        ax.set_title(label, color=INK, weight="bold", fontsize=8.5, pad=4)
        ax.set_xlim(0, ax.dataLim.xmax*1.27)
        ax.set_ylim(7.62, -.6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.5, color=GRID)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, labelsize=7.5, colors=INK)
    fig.supxlabel(r"Profiled step $T_{\mathrm{e2e}}$ (ms)", fontsize=8.5, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               fontsize=8, labelcolor=INK, handlelength=1.2, handletextpad=.4, columnspacing=1.4)
    target = HERE/"figs"/(prefix+"-models.svg")
    fig.savefig(target,metadata={"Date":None})
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
    return fig


if __name__=="__main__":
    plot()
