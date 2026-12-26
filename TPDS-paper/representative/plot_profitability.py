"""Rebuild the Chinese Section 4.4 figures from the existing timing tables."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from paper_plots import INK, GRID, MODES, mode_name

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs" / "profitability"
CONFIGS = ["eager"] + [f"{m}_O{i}" for m in ("ast", "bytecode", "trace") for i in (0, 1)]
BUDGETS = [250, 500, 1000, 3000]


def read(name):
    with (HERE / name).open() as file:
        return list(csv.DictReader(file))


def label(c):
    return mode_name(c) + ("" if c == "eager" else "-" + c[-2:])


def color(c):
    return MODES[mode_name(c)]


def save(fig, name):
    path = OUT / (name + ".svg")
    fig.savefig(path, metadata={"Date": None}, bbox_inches=None)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


# 210 mm page, 18.1 mm side margins, 18 pt column gap.
DOUBLE = (210 - 2*18.1)/25.4
SINGLE = (DOUBLE - 18/72.27)/2


def first(rows):
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.68), sharey=True,
                             gridspec_kw={"width_ratios": [7, 6]})
    fig.subplots_adjust(left=.114, right=.994, bottom=.122, top=.836, wspace=.11)
    rng = np.random.default_rng(44)
    for i, (ax, key, title) in enumerate(zip(axes, ["first_ms", "extra_first_ms"],
            ["(a) First call, $F$ (s)", "(b) Extra cost, $H$ (s)"])):
        ax.set_yscale("log")
        ax.set_title(title, weight="bold", fontsize=7.3, pad=5)
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.tick_params(labelsize=7, pad=2)
        cfgs = CONFIGS[i:]
        for j, c in enumerate(cfgs):
            y = [float(r[key])/1000 for r in rows if r["config"] == c]
            ax.scatter(j+rng.uniform(-.26, .26, len(y)), y, color=color(c), s=2.8,
                       alpha=.47, linewidths=0, zorder=2)
            ax.boxplot(y, positions=[j], widths=.41, showfliers=False, manage_ticks=False,
                       zorder=3, medianprops=dict(color=INK, linewidth=.95),
                       **{k+"props": dict(color=INK, linewidth=.58) for k in ("box","whisker","cap")})
        ax.set_xticks(range(len(cfgs)), ["PN" if c=="eager" else c[0].upper()+c[-1] for c in cfgs])
        ax.set_xlim(-.55, len(cfgs)-.45)
        ax.set_ylim(.01, 600)
    save(fig, "first-call")


def scale(ax, xlabel):
    ax.set_xscale("log")
    ax.set_xlim(95, 35000)
    ax.set_xticks([100, 300, 1000, 3000, 10000, 30000], ["100","300","1k","3k","10k","30k"])
    ax.set_xlabel(xlabel)
    ax.minorticks_off()
    ax.grid()


def coverage(finite, n):
    fig, ax = plt.subplots(figsize=(SINGLE, 2.27))
    fig.subplots_adjust(left=.16,right=.85,bottom=.22,top=.78)
    scale(ax, "Calls after the first invocation, k")
    for c in CONFIGS[1:]:
        k = sorted(int(r["estimated_extra_calls"]) for r in finite if r["config"] == c)
        ax.step([95, *k, 35000], np.r_[0, np.arange(1,len(k)+1),len(k)]*100/n,
                where="post", color=color(c), label=label(c),
                ls="--" if c.endswith("0") else "-", lw=1.05, alpha=.9)
        if c.endswith("1"):
            ax.text(38000, len(k)*100/n, f"{len(k)/n:.1%}", va="center", color=color(c))
    ax.set(ylim=(0,61), ylabel="Break-even coverage (%)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.50,1), frameon=False, columnspacing=.85, handlelength=1.6, handletextpad=.35, fontsize=7.5)
    save(fig, "break-even")


def tradeoff(finite):
    fig, ax = plt.subplots(figsize=(SINGLE, 2.48))
    fig.subplots_adjust(left=.16,right=.95,bottom=.20,top=.80)
    ax.set(xscale="log", yscale="log", xlim=(.09,110), ylim=(.22,80),
           xlabel="Steady-state saving, D (ms)", ylabel="Additional cost, H (s)")
    ax.set_xticks([.1,1,10,100], ["0.1","1","10","100"])
    ax.minorticks_off()
    ax.grid()
    for k in (100, 1000, 10000):
        x = np.array([.09,110])
        ax.plot(x,x*k/1000,ls=":",lw=1,color="#76879a")
        t = 17 if k==100 else .42 if k==1000 else 3.6
        ax.text(t,t*k/1000,f"{k:,}",fontsize=7,rotation=34,va="center",ha="center",color="#52647b",
                bbox=dict(facecolor="white",edgecolor="none",pad=.25))
    for c in CONFIGS[1:]:
        group = [r for r in finite if r["config"] == c]
        ax.scatter([float(r["saving_per_call_ms"]) for r in group],
                   [float(r["extra_first_ms"])/1000 for r in group],
                   marker="o" if c.endswith("0") else "^", s=11, lw=.65, edgecolor=color(c),
                   facecolor="none" if c.endswith("0") else color(c), alpha=.8, label=label(c))
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5,1), frameon=False, handletextpad=.1, columnspacing=.9, handlelength=1, fontsize=7.5)
    save(fig, "cost-saving")


def check_budgets(rows, models):
    """Validate the intervals and print the four rows of Table 10."""
    times = {w: {} for w in models}
    for r in rows:
        times[r["workload"]][r["config"]] = (float(r["first_ms"]), float(r["steady_ms"]))

    def total(pair, n):
        return pair[0] + (n-1)*pair[1]

    # Costs are affine in N. Check both endpoints and the final slope.
    for w, intervals in models.items():
        t = times[w]
        for i, (start, c) in enumerate(intervals):
            end = intervals[i+1][0]-1 if i+1 < len(intervals) else start
            for n in (start, end):
                assert total(t[c], n) == min(total(v, n) for v in t.values())
        assert t[intervals[-1][1]][1] == min(v[1] for v in t.values())

    for n in BUDGETS:
        early = changed = 0
        steady, gated = [], []
        for t in times.values():
            costs = {c: total(v, n) for c, v in t.items()}
            best = min(costs.values())
            fast = min(t, key=lambda c: t[c][1])
            # PyNative is also the gated choice if its steady latency is lowest.
            if costs[fast] > best:
                if costs["eager"] == best:
                    early += 1
                else:
                    changed += 1
            steady.append(costs[fast]/best-1)
            gated.append(min(costs[fast], costs["eager"])/best-1)
        print(f"| {n:,} | {early} | {changed} | {sum(x > .05 for x in steady)} "
              f"| {max(steady):.2%} | {max(gated):.2%} |")


def budget(models):
    fig, ax = plt.subplots(figsize=(SINGLE,2.03))
    fig.subplots_adjust(left=.16,right=.95,bottom=.24,top=.94)
    scale(ax, "Total calls, N")
    thresholds = sorted(s[1][0] for s in models.values() if len(s)>1)
    ax.step([95,*thresholds,35000], [0,*range(1,len(thresholds)+1),len(thresholds)],
            where="post", lw=1.7, color=MODES["AST"])
    ax.set(ylim=(0,43), ylabel="Models benefiting from JIT")
    ax.set_yticks([0,10,20,30,39])
    for n in BUDGETS:
        count = sum(t<=n for t in thresholds)
        ax.vlines(n,0,count,colors="#8193a7",lw=.8,linestyles="--")
        ax.scatter(n,count, color=MODES["AST"], s=17, zorder=4)
        ax.annotate(f"{count}/69", (n,count), xytext=(-5,4), textcoords="offset points",
                    ha="right", weight="bold", fontsize=7.2)
    save(fig,"budget")


def ranges(models):
    names = dict(zip(
        "BERT_pytorch LearningToPaint dcgan densenet121 hf_Bert hf_DistilBert hf_GPT2 hf_Roberta_base mnasnet1_0 mobilenet_v2 mobilenet_v3_large modded_nanogpt nanogpt phlippe_densenet phlippe_resnet pytorch_CycleGAN_and_pix2pix pytorch_stargan pytorch_unet resnet152 resnet18 resnet50 resnext50_32x4d shufflenet_v2_x1_0 simple_gpt speech_transformer squeezenet1_1 timm_efficientnet timm_regnet timm_resnest timm_vision_transformer timm_vovnet torch_multimodal_clip qwen3 repvgg_a2 T5ForConditionalGeneration".split(),
        "BERT (PT)|L2Paint|DCGAN|DenseNet-121|BERT|DistilBERT|GPT-2|RoBERTa-base|MNASNet|MobileNetV2|MobileNetV3-L|Mod. nanoGPT|nanoGPT|DenseNet|ResNet|Cycle+P2P|StarGAN|U-Net|ResNet-152|ResNet-18|ResNet-50|ResNeXt-50|ShuffleNetV2|Simple GPT|Speech TF|SqueezeNet|EfficientNet|RegNet|ResNeSt|ViT|VoVNet|CLIP|Qwen3-0.6B|RepVGG-A2|T5 (HF)".split("|"),strict=True))
    names["Phi-4-mini-instruct"] = "Phi-4-mini"
    palette = {"eager":"#828895","ast_O0":"#69addd","ast_O1":"#174e83","trace_O1":MODES["Trace"]}
    cases = sorted(((s[1][0],w,s) for w,s in models.items() if len(s)>1))
    assert len(cases) == 39
    # Align the three panels in physical points at the manuscript text width.
    width = DOUBLE * 72
    fig = plt.figure(figsize=(DOUBLE, 3.12))
    panel = width / 3
    for col in range(3):
        group = cases[13*col:13*(col+1)]
        bar_width = 58
        offset = 55 if col == 2 else 59
        ax = fig.add_axes([(panel*col+offset)/width, .066, bar_width/width, .754])
        ax.set(xscale="log", xlim=(100,30000), ylim=(12.5,-.5))
        ax.set_xticks([100,1000,30000], ["100","1k","30k"])
        ax.set_yticks([])
        ax.tick_params(labelsize=7, pad=3)
        ax.minorticks_off()
        ax.grid(axis="x", linewidth=.5)
        trans = ax.get_yaxis_transform()
        left = (3-offset)/bar_width
        first_x = ((140 if col == 2 else 135)-offset)/bar_width
        right = (162-offset)/bar_width
        for x, title, align in [(left,"Model","left"),(.5,"Calls, $N$","center"),
                                (first_x,"First","right"),(right,"Next","right")]:
            ax.text(x,-1.13,title,transform=trans,ha=align,va="center",weight="bold",fontsize=7)
        for y in (-.5,12.5):
            ax.plot([left,right],[y,y],transform=trans,clip_on=False,color="#8494a6",lw=.55)
        for i,(_,w,s) in enumerate(group):
            if i % 2:
                ax.axhspan(i-.5,i+.5,xmin=left,xmax=right,clip_on=False,color="#f2f5f8",
                           linewidth=0,zorder=-1)
            key = w.split("/")[-1]
            ax.text(left,i,names.get(key,key),transform=trans,ha="left",va="center",fontsize=7)
            for (start,c),(end,_) in zip(s,s[1:]+[(30000,None)]):
                ax.barh(i,end-start,left=start,color=palette[c],height=.62)
            for j,x in enumerate((first_x,right),1):
                ax.text(x,i,str(s[j][0]) if len(s)>j else "–",ha="right",va="center",
                        color=INK if len(s)>j else "#97a5b4",transform=trans,fontsize=7)
    fig.legend(handles=[Patch(color=v,label=label(c)) for c,v in palette.items()],
               loc="upper center",ncol=4,frameon=False,fontsize=8.5,handlelength=1.6)
    save(fig,"ranges")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mpl.rcParams.update({"svg.hashsalt":"profitability","font.size":8,"axes.titlesize":8.5,
        "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
        "axes.edgecolor":"none","axes.axisbelow":True,"grid.color":GRID,"grid.linewidth":.55,
        "xtick.major.size":0,"ytick.major.size":0,"xtick.minor.visible":False,"ytick.minor.visible":False})
    models = {r["workload"]:[(int(n),c) for n,c in (v.split(":") for v in r["optimal_from"].split())]
              for r in read("model-budgets.csv")}
    rows = [r for r in read("all-metrics.csv") if r["workload"] in models and r["status"]=="ok"]
    finite = [r for r in rows if r["estimated_extra_calls"]]
    assert (len(models),len(rows),len(finite)) == (69,451,162)
    check_budgets(rows, models)
    first(rows)
    coverage(finite,len(models))
    tradeoff(finite)
    budget(models)
    ranges(models)
