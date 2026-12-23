"""Print-sized panels for the two-column paper. Dimensions in inches."""
from math import log10, sqrt
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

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


# The following single-column figures use points for both layout and type.
WIDTH = 72 * SINGLE
HERE = Path(__file__).resolve().parent
MUTED = "#415366"
RULE = "#92a0ae"


def canvas(height):
    fig = plt.figure(figsize=(SINGLE, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, text, size=9, align="left", *, bold=False, color=INK):
    return ax.text(x, y, text, ha=align, va="center", fontsize=size,
                   color=color, weight="bold" if bold else "normal")


def motivation(rows):
    """Matched scales for (a) and (b), a separate seconds scale for (c)."""
    fig, ax = canvas(181)
    panels = [
        ("(a) AlexNet", "torchbench/alexnet", ("eager", "ast_O1")),
        ("(b) CBAM Block", "subgraph/cbam_block", ("ast_O1", "bytecode_O1")),
        ("(c) ResNet-50", "torchbench/resnet50", ("eager", "ast_O1")),
    ]
    left, right = 51, 218
    for i, (title, case, configs) in enumerate(panels):
        y = 8 + 60 * i
        seconds = i == 2
        metric = "total_ms" if seconds else "steady_ms"
        units = "Time for 100 calls (s)" if seconds else "Steady-state latency (ms)"
        ticks = [0, 5, 10, 15] if seconds else [0, 2, 4, 6]
        scale = (right - left) / ticks[-1]
        label(ax, 2, y, title, bold=True)
        label(ax, WIDTH - 2, y, units, align="right", color=MUTED)
        for tick in ticks:
            x = left + tick * scale
            ax.vlines(x, y + 9, y + 36, color=GRID if tick else RULE, lw=.6)
            label(ax, x, y + 43, str(tick), 8.5, "center", color=MUTED)
        for j, cfg in enumerate(configs):
            name = mode_name(cfg)
            value = float(rows[case, cfg][metric]) / (1000 if seconds else 1)
            center = y + 16 + 13 * j
            label(ax, left - 5, center, name, align="right")
            ax.barh(center, value * scale, left=left, height=8.5,
                    color=MODES[name], linewidth=0, zorder=3)
            label(ax, left + value * scale + 3, center, f"{value:.3f}", 9,
                  color=INK).set_bbox(dict(facecolor="white", edgecolor="none", pad=.25))
        if i != 2:
            ax.axhline(y + 52, color=GRID, lw=.65)
    return fig


def swarm(xs, spacing):
    """Stack points at their exact x coordinates, allowing for marker size."""
    placed = []
    for x in sorted(xs):
        candidates = [0.]
        neighbors = [(u, v) for u, v in placed if x - u < spacing]
        for u, v in neighbors:
            offset = sqrt(spacing**2 - (x - u)**2)
            candidates.extend((v - offset, v + offset))
        y = next(y for y in sorted(candidates, key=abs)
                 if all((x-u)**2 + (y-v)**2 >= spacing**2 - 1e-6 for u, v in neighbors))
        placed.append((x, y))
    return placed


def optimization_pairs(rows):
    """Plot signed latency deltas for the paired model runs only."""
    fig, ax = canvas(217)
    left, right = 3, 161
    top, pitch = 17, 57
    bottom = top + 3 * pitch
    columns = (183, 212, 239)

    def pos(delta):
        return left + (delta + 36) * (right - left) / 56

    label(ax, left, 8, "Faster at O1", 8.5, color=MUTED)
    label(ax, right, 8, "Slower at O1", 8.5, "right", color=MUTED)
    for x, text in zip(columns, ("<−5%", "±5%", ">5%")):
        label(ax, x, 8, text, 8.5, "center", bold=True)
    ax.add_patch(Rectangle((pos(-5), top), pos(5)-pos(-5), bottom-top,
                           color="#e6edf4", lw=0))
    ax.vlines(pos(0), top, bottom, color=RULE, ls=(0, (3, 2)), lw=.7)
    ax.vlines(166, 2, bottom, color=GRID, lw=.7)
    for i in range(4):
        ax.axhline(top + i * pitch, color=RULE if i in (0, 3) else GRID, lw=.65)
    annotations = {("AST", "model/LLMs/qwen3"): "Qwen3",
                   ("Bytecode", "torchbench/timm_vision_transformer"): "ViT"}
    for i, mode in enumerate(("AST", "Bytecode", "Trace")):
        center = top + (i + .5) * pitch
        data = [(r["workload"], float(r["delta_pct"])) for r in rows
                if r["group"] == "Models" and r["frontend"] == mode]
        color = MODES[mode]
        label(ax, left, center - 16, f"{mode} (n = {len(data)})", 8.5, bold=True, color=color)
        dots = swarm([pos(d) for _, d in data], 2.18)
        assert all(left < x < right and abs(y) < pitch / 2 - 1 for x, y in dots)
        ax.scatter([x for x, y in dots], [center+y for x, y in dots],
                   color=color, linewidths=0, s=1.9**2, zorder=3)
        for workload, delta in data:
            name = annotations.get((mode, workload))
            if name:
                label(ax, max(17, pos(delta)), center + 10, name, 8.5, "center")
        counts = (sum(d < -5 for _, d in data), sum(abs(d) <= 5 for _, d in data),
                  sum(d > 5 for _, d in data))
        for j, (x, n) in enumerate(zip(columns, counts)):
            label(ax, x, center, str(n), 9.5, "center", bold=j == 1)
    for tick in (-30, -20, -10, 0, 10, 20):
        x = pos(tick)
        ax.vlines(x, bottom, bottom + 2.5, color=RULE, lw=.6)
        label(ax, x, bottom + 9, str(tick).replace("-", "−"), 8.5, "center")
    label(ax, WIDTH / 2, bottom + 22, "Steady-state latency change from O0 to O1 (%)", 9, "center")
    return fig


def switches(cases, ranges):
    """Keep exact switch values in columns, even for very short intervals."""
    styles = {"eager": ("PyNative", "#e1e6ed", None),
              "ast_O0": ("AST-O0", "#205589", None),
              "ast_O1": ("AST-O1", "#68a9d9", "///"),
              "trace_O1": ("Trace-O1", "#00766a", "...")}
    intervals = {name: [r for r in ranges if r["workload"] == w] for w, name in cases}
    order = sorted(intervals, key=lambda k: int(intervals[k][1]["first_total"])
                   if len(intervals[k]) > 1 else float("inf"))
    left, right = 65, 178
    top, pitch = 36, 14
    bottom = top + pitch * len(order)
    fig, ax = canvas(bottom + 30)

    def pos(n):
        return left + log10(n / 100) / log10(20000 / 100) * (right-left)

    def segment(x, y, width, cfg):
        _, fill, texture = styles[cfg]
        ax.add_patch(Rectangle((x, y-4.7), width, 9.4, facecolor=fill, lw=0,
                               hatch=texture, edgecolor="white"))

    for x, (cfg, (name, _, _)) in zip((2, 66, 127, 188), styles.items()):
        segment(x, 8, 13, cfg)
        label(ax, x + 16, 8, name, 8.5)
    ax.axhline(17, color=RULE, lw=.65)
    label(ax, left - 5, 26, "Model", 8.5, "right", bold=True)
    label(ax, (left+right)/2, 26, "Fastest configuration", 8.5, "center", bold=True)
    for x, title in [(198, "First"), (234, "Next")]:
        label(ax, x, 26, title, 8.5, "center", bold=True)
    ax.axhline(top - 1, color=GRID, lw=.65)
    for i, model in enumerate(order):
        center = top + (i+.5) * pitch
        label(ax, left - 5, center, model, 8.5, "right")
        parts = intervals[model]
        assert parts[0]["config"] == "eager" and len(parts) <= 3
        for part in parts:
            start = max(100, int(part["first_total"]))
            end = int(part["last_total"]) + 1 if part["last_total"] else 20000
            segment(pos(start), center, pos(end)-pos(start), part["config"])
        for j, x in enumerate((198, 234), 1):
            number = f"{int(parts[j]['first_total']):,}" if j < len(parts) else "—"
            label(ax, x, center, number, 8.5, "center", color=INK if j < len(parts) else RULE)
    ax.hlines(bottom + 1, left, right, color=RULE, lw=.65)
    for calls, text in ((100, "100"), (300, "300"), (1000, "1k"), (5000, "5k"), (20000, "20k")):
        x = pos(calls)
        ax.vlines(x, top, bottom, color=GRID, lw=.5, zorder=0)
        ax.vlines(x, bottom+1, bottom+3, color=RULE, lw=.65)
        label(ax, x, bottom + 9, text, 8.5, "center")
    label(ax, (left+right)/2, bottom + 22, "Total forward calls N", 9, "center")
    return fig


@mpl.rc_context({"svg.hashsalt": "MindJITBench", "svg.fonttype": "path",
                 "pdf.fonttype": 42, "pdf.use14corefonts": False, "hatch.linewidth": .55})
def save_column(fig, stem):
    """Write deterministic vector artwork for GitHub and the typeset paper."""
    for ext, meta in (("svg", {"Date": None}), ("pdf", {"CreationDate": None})):
        path = HERE / "figs" / f"{stem}.{ext}"
        fig.savefig(path, metadata=meta)
        if ext == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
