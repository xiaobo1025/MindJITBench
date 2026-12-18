"""从论文已有的 日志及 IR 提取第 5 节的失败位置，不启动实验。"""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "experiments"
MAIN = EXP / "data/20261208_114721_746682"
CAPTURE = EXP / "fullgraph/20261217_113012_324038"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def inspect(case, cfg, study, batch=CAPTURE):
    folder = (MAIN if study == "timing" else batch) / case / cfg
    if study != "timing":
        folder /= "capture"
    log = (folder / "run.log").read_text(errors="replace")
    source = EXP / case / "source_model.py"
    rec = dict(study=study, case=case, config=cfg, log=str(folder.relative_to(EXP)/"run.log"),
               stage="", evidence="", source="", statement="", ir="")
    if study != "timing":
        e = json.loads((folder/"evidence.json").read_text())
        assert (e["case"],e["config"]) == (case,cfg)
    if study == "fullgraph":
        assert e["phase"] == "forward_0" and not e["calls"]
        reason = re.search(r"Unsupported: Reason: (.*)", log)[1].strip()
        assert reason in ("Unsupported function", "Trace loop control flow failed")
        sites = re.findall(r"In file .*?/source_model.py:(\d+)\n([^\n]+)",log)
        line, statement = sites[-1]
        assert source.read_text().splitlines()[int(line)-1].strip()==statement.strip()
        rec.update(stage="forward_0", evidence=reason, source=f"{source.relative_to(EXP)}:{line}",
                   statement=statement.strip())
    elif case=="subgraph/embedding_mixer":
        error = next(x for x in log.splitlines() if x.startswith("TypeError: Function Embedding"))
        assert "GetNewInputsBySignatures" in log and "_jit_trace_end" in log
        assert "source_model.py:58" in log and "input 1" in error and "Tensor[Float16]" in error
        rec.update(stage="end_graph", evidence=error, source=f"{source.relative_to(EXP)}:58",
                   statement=source.read_text().splitlines()[57].strip())
        if study == "timing":
            ir = (folder/"rank_0/om/analyze_fail.ir").read_text()
            assert "T-PrimFunc-Embedding(%para1_arg0, %para5_arg4," in ir
            rec["ir"]="analyze_fail.ir: Embedding(%para1_arg0, %para5_arg4, ...)"
        else:
            assert e["phase"]=="forward_0" and not e["calls"]
    elif study == "timing":
        assert "run_graph(phase, jit_config, args)" in log and "ProcessVmArgInner" in log
        assert "RuntimeError: i:1 output of range:1" in log
        rec.update(stage="cached_run_graph",evidence="ProcessVmArgInner: i:1 output of range:1")
    else:
        keys = re.findall(r"JIT_CACHE_DEBUG.*?arguments_key=(\d+).*?reuse=(\w+)",log)
        assert keys == [(str(i), "False") for i in range(3)]
        assert [c["python_calls"] for c in e["calls"]]==[1,1,1]
        for pattern in ("00_type_inference_*.ir","[0-9][0-9]_execute_*.ir"):
            files=list((folder/"graphs").glob(pattern))
            assert len(files)==3
            for f in files:
                ir=f.read_text()
                assert "# Total params: 1\n" in ir and "%para1_arg4:" in ir
                for n in (48,24,16,8):
                    assert f"MatMulExt(Tensor(shape=[{n}, 256]" in ir
        rec.update(stage="recaptured",evidence="keys="+"/".join(k for k,v in keys)+"; Python calls=1/1/1",
                   ir="3 type_inference + 3 execute: arg4 only; expert tokens stored as Tensor constants")
    return rec


def main():
    failed = {(r["workload"],r["config"]) for r in rows(HERE/"metrics.csv") if r["status"]=="failed"}
    assert failed == {("subgraph/"+case,"trace_"+opt) for case in ("embedding_mixer","moe_routed")
                      for opt in ("O0","O1")}
    result = []
    for case,cfg in sorted(failed):
        assert any(r["config"]==cfg and int(r["returncode"])!=0
                   for r in rows(MAIN/case/"failures.csv"))
        result.extend(inspect(case,cfg,study) for study in ("timing","replay"))
    sites = {}
    for r in rows(HERE/"capture-cases.csv"):
        if r["fullgraph_ok"]=="0":
            assert r["config"].startswith("bytecode_") and r["case"].startswith("subgraph/")
            assert r["execute_ir"]=="0"
            rec = inspect(r["case"],r["config"],"fullgraph",CAPTURE.parent/r["batch"])
            site = rec["source"],rec["evidence"]
            assert sites.setdefault(r["case"],site)==site
            result.append(rec)
    assert len(result)==34 and len(sites)==13
    with (HERE/"failure-evidence.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(result)


if __name__=="__main__":
    main()
