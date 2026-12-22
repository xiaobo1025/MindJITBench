"""离线复算 910B2 三个模型的时间线与图 10。"""
import argparse
import json
from analyze_profile6 import BATCH, HERE, main, read

EXTRA = BATCH.parent / "20261218_133502_286365"
MODELS = [("hf_Bert","BERT"), ("dcgan","DCGAN"), ("alexnet","AlexNet")]


def verify():
    manifest = json.loads((EXTRA/"manifest.json").read_text())
    metrics = {(r["workload"],r["config"]):r for r in read(HERE/"metrics.csv")}
    jobs = read(EXTRA/"results.csv")
    expected = {(case,cfg,stage) for case,cfg in metrics if case in {"torchbench/"+m for m,_ in MODELS}
                for stage in ("cold","steady")}
    assert len(expected)==42 and {tuple(j) for j in manifest["jobs"]}==expected
    assert [[r["case"],r["config"],r["stage"]] for r in jobs]==manifest["jobs"]
    assert "910B2" in (EXTRA/"device.txt").read_text()
    for r in jobs:
        key = r["case"],r["config"]
        assert r["returncode"]=="0" and r["main_speedup"]==metrics[key]["steady_speedup"]
        e = json.loads((EXTRA/r["directory"]/"entry.json").read_text())
        assert all(e[k]==r[k] for k in ("case","config","stage")) and e["mindspore"]=="2.8.0"
    main(EXTRA,"profile3",3)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    if not parser.parse_args().plot_only:
        verify()
    from plot_profile6 import plot
    plot("profile3", [(name, label) for name, label in MODELS if name != "dcgan"])
    target = HERE/"figs/profile3-models.svg"
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")
