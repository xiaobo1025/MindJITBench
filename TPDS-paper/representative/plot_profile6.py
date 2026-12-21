"""Render Fig. 10 from the checked CSV, without requiring an Ascend device."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from analyze_profile6 import HERE, read

PARTS = [("pre_ms", "Before first task $T_{\\mathrm{pre}}$", "#4876a5"),
         ("device_ms", "Device activity $T_{\\mathrm{dev}}$", "#168b81"),
         ("gap_ms", "Inter-task gaps $T_{\\mathrm{gap}}$", "#edb261"),
         ("post_ms", "After last task $T_{\\mathrm{post}}$", "#976891")]
MODELS = [("resnet50", "ResNet-50"), ("resnet152", "ResNet-152"),
          ("speech_transformer", "Speech Transformer")]


def plot(prefix="profile6", models=MODELS):
    rows = {(r["case"].split("/")[1],r["config"]):r
            for r in read(HERE/(prefix+"-selected.csv")) if r["stage"]=="steady"}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"svg.hashsalt":"profile6",
                        "text.color":"#182e45","xtick.color":"#24394e","ytick.color":"#41566a"})
    fig, axes = plt.subplots(1,3,figsize=(12,3.6))
    fig.subplots_adjust(left=.052,right=.995,bottom=.22,top=.77,wspace=.16)
    for ax,(model,label) in zip(axes,models):
        for x,cfg in enumerate(["eager","ast_O0","ast_O1","bytecode_O0","bytecode_O1","trace_O0","trace_O1"]):
            row = rows[model,cfg]
            y = 0
            for key,name,color in PARTS:
                h = float(row[key])
                ax.bar(x,h,bottom=y,color=color,width=.74,label=name if not x else None)
                y += h
            ax.annotate(f"{y:.1f}", (x,y),xytext=(0,3),textcoords="offset points",
                        ha="center",fontsize=8.5,weight="medium")
        for x in (.5,2.5,4.5):
            ax.axvline(x,color="#dbe1e8",lw=.7,ls=":")
        ax.set_title(label,loc="left",weight="bold",fontsize=11,pad=7)
        ax.set_ylim(0,ax.get_ylim()[1]*1.10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.6,color="#dde5eb")
        ax.set_xticks(range(7),["$p$"]+["O0","O1"]*3)
        for x,name in [(1.5,"AST"),(3.5,"Bytecode"),(5.5,"Trace")]:
            ax.text(x,-.19,name,ha="center",transform=ax.get_xaxis_transform(),weight="medium")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=4)
    axes[0].set_ylabel("Profiled step $T_{\\mathrm{e2e}}$ (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False,fontsize=10)
    target = HERE/"figs"/(prefix+"-models.svg")
    fig.savefig(target,metadata={"Date":None})
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
    return fig


if __name__=="__main__":
    plot()
