"""Draw the Bytecode-O1 call boundary from the ResNet block and the paired log."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "experiments/subgraph"
src = (SUB / "resnet_block/source_model.py").read_text().splitlines()
helper = (SUB / "graph_ops.py").read_text().splitlines()
with (HERE / "bytecode-boundary.csv").open() as f:
    runs = {r["setting"]:r for r in csv.DictReader(f) if r["case"]=="subgraph/resnet_block"}
assert runs["default"]["source_model_line"] == "52"
assert "module is graph_ops" in runs["default"]["first_forbidden"]
assert runs["allow_graph_ops"]["completed"] == "3"
assert src[51].strip().startswith("skip = conv2d") and helper[32].strip().startswith("return mint_nn.conv2d")

mpl.rcParams.update({"pdf.fonttype":42, "svg.hashsalt":"ResNetBoundary", "svg.fonttype":"path"})
ink, gray, blue = "#162b40", "#526579", "#235b93"
fig = plt.figure(figsize=(237/72, 266/72))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 237), ylim=(266, 0))
ax.axis("off")

def label(x, y, s, color=ink, size=8, bold=False, mono=False, align="left"):
    ax.text(x, y, s, ha=align, va="center", color=color, fontsize=size,
            fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans",
            fontweight="bold" if bold else "normal")

def rule(x, y, end, color, style="-"):
    ax.plot([x,end],[y,y], lw=.52, ls=style, color=color)

def band(x, y, width, height, color):
    ax.add_patch(Rectangle((x,y),width,height,color=color,lw=0))

def arrow(x, y, end, color):
    ax.add_patch(FancyArrowPatch((x,y),(x,end),arrowstyle="-|>",mutation_scale=7,
                                 shrinkA=0,shrinkB=0,linewidth=.85,color=color))

# Stack both policies at the manuscript's native single-column width.
for i, top in enumerate((0, 137)):
    c, pale = (("#bd1e2d", "#fde8eb"), ("#006d63", "#def3ee"))[i]
    title = ("(a) Default inlining policy", "(b) Inlining enabled for graph_ops")[i]
    setting = ("# No additional modules", 'allowed_inline_modules = ["graph_ops"]')[i]
    label(2, top+5, title, size=8, bold=True)
    label(2, top+14.5, setting, c, 7.1, True, True)
    rule(1, top+20, 236, ink)
    label(3, top+26, "source_model.py", blue, 7.1, True, True)
    label(234, top+26, "JIT entry: workload", gray, 7, align="right")
    band(1, top+54.75, 235, 8.5, pale)
    caller = [(57, "def workload(x, ...):"), (58, "    return resnet_block(x, ...)"),
              (51, "def resnet_block(x, ...):"), (52, src[51]), (None, "    ...")]
    for j, (n, line) in enumerate(caller):
        y = top+34.7+j*8.1
        label(12, y, str(n or ""), gray, 6.9, mono=True, align="right")
        label(17, y, line, c if n==52 else ink, 7.1, n==52, True)

    rule(1, top+75.5, 236, "#8796a5", (0,(3,2)))
    label(234, top+69, "Module boundary", gray, 7, align="right")
    arrow(79, top+64, top+(87 if i else 72), c)
    label(90, top+82, ("Capture stops here", "Enter helper")[i], c, 7.1, True)
    label(3, top+82, "graph_ops.py", blue if i else gray, 7.1, True, True)
    band(1, top+88, 235, 24, pale if i else "#f1f3f5")
    for j, (n, line) in enumerate([(31, helper[30]), (32, "  ..."), (33, "  " + helper[32].strip())]):
        y = top+92+j*8
        label(12, y, str(n), gray, 6.9, mono=True, align="right")
        color = (c if n==33 else ink) if i else "#677482"
        label(17, y, line, color, 6.55 if n==33 else 7.05, bool(i and n==33), True)
    rule(1, top+115, 236, c)
    label(2, top+122.5, ("Full-graph check fails", "Full-graph check passes")[i], c, 7.1, True)
    label(235, top+122.5, ("Helper outside the inlining scope", "Bytecode reaches the convolution")[i],
          ink, 7, align="right")

svg = HERE / "figs/bytecode-boundary.svg"
fig.savefig(svg, metadata={"Date": None})
# Normalize trailing spaces in the generated SVG path coordinates.
svg.write_text(svg.read_text().replace(" \n", "\n"))
fig.savefig(HERE.parent/"latex/figs/bytecode-boundary.pdf", metadata={"CreationDate":None})
