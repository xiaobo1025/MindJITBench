"""Audit timing and saved values from the operator entry control, then plot Fig. 5."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
BATCH = EXP / "entry_performance/20261217_140410_131961"
MAIN = EXP / "data/20261208_114721_746682"
sys.path.insert(0, str(EXP))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timing(path):
    steps = read(path/"step_raw.csv")
    assert [int(x["step_id"]) for x in steps] == list(range(100))
    t = [float(x["duration_ms"]) for x in steps]
    assert all(math.isfinite(v) and v>0 for v in t)
    return t[0],mean(sorted(t[20:])[20:60])


def arrays(folder):
    out = []
    for i in range(3):
        with np.load(folder/f"x{i}.npz",allow_pickle=False) as a:
            out.append(tuple(a[k] for k in a.files))
    return out


def audit():
    from paper_outputs import compare
    manifest = json.loads((BATCH/"manifest.json").read_text())
    assert not manifest["paired"] and manifest["wrapped_source"]==MAIN.name
    assert not manifest["fullgraph"] and manifest["rounds"]==1
    pairs = read(BATCH/"pairs.csv")
    assert len(pairs)==70 and {(p["case"],p["config"]) for p in pairs}=={
        (c,k) for c in manifest["ops"] for k in manifest["configs"]}
    rows, details = [], []
    for p in pairs:
        case,cfg = p["case"],p["config"]
        d = BATCH/"round_01"/case/cfg/"direct"
        assert p["direct_status"]==p["wrapped_status"]=="ok"
        assert json.loads((d/"entry.json").read_text())["entry"]=="direct"
        ref,got = arrays(d.parent.parent/"eager/direct"),arrays(d)
        ok = [compare(x,y)["passed"] for x,y in zip(ref,got)]
        distinct = all(not compare(ref[i],ref[j])["passed"] for i,j in ((0,1),(0,2),(1,2)))
        check = distinct and all(ok)
        assert str(check)==p["direct_verified"]
        if case=="ops/transpose/1024":
            x = np.random.default_rng(1024).standard_normal((1024,16)).astype(np.float32)
            for i in range(3):
                z = x if not i else (x+.25*np.random.default_rng(1700+i).standard_normal(x.shape)).astype(np.float32)
                assert np.array_equal(ref[i][0],z.T)
                y = got[i][0]
                details.append(dict(config=cfg,sample=i,elements=y.size,
                    equal_to_x0=int(np.sum(y==got[0][0])),different_from_reference=int(np.sum(y!=z.T)),
                    max_abs=float(np.max(np.abs(y.astype(float)-z.T))),passed=ok[i]))
        row = dict(case=case,config=cfg,direct_verified=int(check))
        for label, folder in [("wrapped",MAIN/case/cfg),("direct",d)]:
            first,steady = timing(folder)
            _,baseline = timing(MAIN/case/"eager" if label=="wrapped" else d.parent.parent/"eager/direct")
            for k,v in [("first_ms",first),("steady_ms",steady),("speedup",baseline/steady)]:
                key = label+"_"+k
                assert math.isclose(v,float(p[key]),rel_tol=1e-12)
                row[key] = v
        row["wrapped_over_direct"] = row["wrapped_steady_ms"]/row["direct_steady_ms"]
        rows.append(row)
    write("entry-pairs.csv",rows)
    write("transpose-replay.csv",details)


def summarize(rows):
    summaries = []
    for cfg in dict.fromkeys(r["config"] for r in rows):
        g = [r for r in rows if r["config"]==cfg and int(r["direct_verified"])]
        record = dict(config=cfg,n=len(g),
            direct_lower_steady=sum(float(r["wrapped_over_direct"])>1 for r in g),
            direct_lower_first=sum(float(r["direct_first_ms"])<float(r["wrapped_first_ms"]) for r in g),
            direct_beats_eager=sum(float(r["direct_speedup"])>1 for r in g))
        for col in ("wrapped_speedup","direct_speedup","wrapped_over_direct","wrapped_first_ms","direct_first_ms"):
            record[col+"_gmean"] = geometric_mean(float(r[col]) for r in g)
        summaries.append(record)
    write("entry-summary.csv",summaries)


def plot(rows):
    matplotlib.rcParams["svg.hashsalt"]="mindjit-entry"
    fig, axes = plt.subplots(2,1,figsize=(10.6,4.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.081,right=.993,top=.85,bottom=.10,hspace=.36)
    for i,ax in enumerate(axes):
        cfg = f"bytecode_O{i}"
        jit = [r for r in rows if r["config"]==cfg]
        eager = {r["case"]:r for r in rows if r["config"]=="eager"}
        x = np.arange(len(jit))
        for j,(name,color,field) in enumerate([("PyNative","#236783","eager"),("Bytecode","#ae572d","jit")]):
            for k,entry in enumerate(("wrapped","direct")):
                values = [float((eager[r["case"]] if field=="eager" else r)[entry+"_steady_ms"]) for r in jit]
                ax.bar(x+(j-.5)*.42+(k-.5)*.18,values,.16,edgecolor=color,lw=.9,
                       color=color if k else "white",hatch=None if k else "////",
                       label=name+" · "+entry)
        ax.set_title(f"Bytecode-O{i}",loc="left",weight="bold",fontsize=10)
        ax.set_ylim(0,1.1)
        ax.set_yticks([0,.25,.5,.75,1])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dae1e6",lw=.65)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9)
        ax.set_xlim(-.55,len(jit)-.45)
    axes[-1].set_xticks(x,[r["case"].split("/")[1] for r in jit])
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False,fontsize=10)
    fig.supylabel("Steady-state latency (ms)",x=.008,fontsize=10)
    fig.savefig(HERE/"figs/entry-performance.svg",metadata={"Date":None})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only",action="store_true")
    if not parser.parse_args().plot_only:
        audit()
    data=read(HERE/"entry-pairs.csv")
    summarize(data)
    plot(data)
