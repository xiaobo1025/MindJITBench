"""Print-sized panels for the two-column paper. Dimensions in inches."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SINGLE, DOUBLE = 3.5, 7.16
INK, GRID = "#1d3044", "#dce3ea"
MODES = {"PyNative": "#465569", "AST": "#2066ac", "Bytecode": "#c45319", "Trace": "#00816f"}


def mode_name(cfg):
    return {"eager": "PyNative", "ast": "AST", "bytecode": "Bytecode",
            "trace": "Trace"}[cfg.split("_")[0]]


def rates(counts, audit=False):
    """Each cell represents 0–100% of its own denominator."""
    fig, ax = plt.subplots(figsize=(SINGLE, 1.82 if audit else 1.57))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(-.86, 3), ylim=(4.4 if audit else 4.15, -.62))
    ax.axis("off")

    def label(x, y, text, **kw):
        ax.text(x, y, text, va="center", fontsize=8, color=INK, **kw)

    for j, name in enumerate(("Operators", "Subgraphs", "Models")):
        label(j+.5, -.31, name, ha="center", weight="bold")
    if audit:
        for y, title in [(.35, "(a) Strict full-graph execution"), (2.98, "(b) Forward MindIR audit")]:
            label(-.81, y, title, weight="bold")
    for i, (mode, cells) in enumerate(counts.items()):
        y = ([1, 1.95, 3.65] if audit else [.46, 1.45, 2.44, 3.43])[i]
        label(-.81, y, mode)
        for j, (passed, tested) in enumerate(cells):
            label(j+.5, y-.1, f"{passed}/{tested}", ha="center")
            for fraction, color in [(1, GRID), (passed/tested, MODES[mode])]:
                ax.barh(y+.27, .77*fraction, left=j+.115, height=.14, color=color)
    return fig


def line_grid(operators):
    """Two rows of six panels with a single shared legend."""
    fig, axes = plt.subplots(2, 6, figsize=(DOUBLE, 2.68), sharex=True, sharey=operators)
    fig.subplots_adjust(left=.084, right=.978, bottom=.165, top=.814,
                        hspace=.55, wspace=.26 if operators else .52)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a4b2bf")
        ax.tick_params(length=0, labelsize=7, colors=INK, pad=2, labelbottom=ax.get_subplotspec().is_last_row())
        if operators:
            ax.set_yscale("log")
            ax.set_yticks([.001, .01, .1, 1], ["0.001", "0.01", "0.1", "1"])
            ax.set_ylim(.001, 1)
            ax.set_xticks([0, 4, 8, 13], ["1", "16", "256", "8192"])
            ax.set_xlim(-.3, 13.3)
        else:
            ax.tick_params(axis="x", pad=4)
            ax.set_xticks([0, 1000, 2000, 3000], ["0", "1k", "2k", "3k"])
            ax.set_xlim(0, 3000)
            ax.locator_params(axis="y", nbins=3)
        ax.minorticks_off()
    fig.supxlabel("Input size $n$" if operators else "Total forward calls $N$", fontsize=8.5, color=INK)
    fig.supylabel(r"Steady-state speedup $S_{w,c}$ (×)" if operators else
                  r"Estimated time $\widehat{T}_{w,c}(N)$ (s)", fontsize=8.5, x=.003, color=INK)
    handles = []
    for level in ("O0", "O1"):
        for mode in list(MODES)[1:]:
            handles.append(Line2D([], [], label=mode+"-"+level, **line_style(mode, level)))
    if not operators:
        handles.insert(0, Line2D([], [], label="PyNative", color=MODES["PyNative"], lw=1.4))
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", frameon=False,
               fontsize=7.5, columnspacing=1.2 if operators else .85,
               handlelength=2 if operators else 1.6, handletextpad=.4, labelcolor=INK)
    return fig, axes


def line_style(mode, level):
    dashed = level == "O0"
    dark = {"AST": "#104785", "Bytecode": "#a63708", "Trace": "#006059"}
    light = {"AST": "#5098dc", "Bytecode": "#ef8c50", "Trace": "#37b99f"}
    color = (dark if dashed else light).get(mode, MODES[mode])
    return dict(color=color, lw=1 if dashed else 1.1, zorder=4 if dashed else 3,
                ls=(0, (3, 2)) if dashed else "-")


def switches(cases, ranges):
    styles = {"eager": ("PyNative", "#dce3eb"), "ast_O0": ("AST-O0", "#215781"),
              "ast_O1": ("AST-O1", "#7cbbe1"), "trace_O1": ("Trace-O1", "#087e73")}
    intervals = {name: [r for r in ranges if r["workload"] == w] for w, name in cases}
    order = sorted(intervals, key=lambda k: intervals[k][1]["first_total"]
                   if len(intervals[k]) > 1 else float("inf"))
    fig, ax = plt.subplots(figsize=(DOUBLE, 3.18))
    fig.subplots_adjust(left=.16, right=.97, top=.887, bottom=.155)
    ax.set_xscale("log")
    ax.set_xticks([100,200,500,1000,2000,5000,10000,20000],
                  ["100","200","500","1k","2k","5k","10k","20k"])
    ax.minorticks_off()
    ax.set(xlim=(100,20000), ylim=(len(order)-.45,-.55))
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Total forward calls $N$", fontsize=8.5, color=INK)
    ax.tick_params(length=0, labelsize=8, colors=INK)
    ax.spines[:].set_visible(False)
    for i, name in enumerate(order):
        for r in intervals[name]:
            start = max(100, r["first_total"])
            end = r["last_total"]+1 if r["last_total"] else 20000
            cfg = r["config"]
            ax.barh(i, end-start, left=start, height=.82, color=styles[cfg][1])
            if start > 100:
                ax.annotate(f"{start:,}", (start, i), xytext=(2,0), textcoords="offset points",
                            va="center", fontsize=7, color=INK if cfg=="ast_O1" else "white")
    ax.legend(handles=[Patch(facecolor=c, label=l) for l,c in styles.values()],
              ncol=4, loc="lower center", bbox_to_anchor=(.5,1), frameon=False, fontsize=8)
    return fig
