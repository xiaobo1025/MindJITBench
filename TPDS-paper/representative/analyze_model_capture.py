"""Rebuild model evidence for Fig. 5 from the completed extension and archived cases."""
import hashlib
import json
from collections import Counter

from analyze_fullgraph import BATCH, HERE, read, write
from audit_trace import inspect_graph

EXTRA = BATCH.parent / "20261221_153534_095609"
CONFIGS = [f"{m}_O{i}" for m in ("ast", "bytecode", "trace") for i in range(2)]


def reason(text):
    # Classify only the exception message, without inferring its root cause.
    for marker, label in [
        ("Unsupported function", "unsupported_function"),
        ("Data-dependent conditional", "data_dependent_control"),
        ("Lazy Async copy failed", "copy_error"),
        ("aclnnInplaceCopy failed", "copy_error"),
        ("Sync all streams failed", "sync_error"),
        ("getattr(", "getattr_error"),
        ("Int64", "int64_error"),
    ]:
        if marker in text:
            return label
    raise ValueError(text)


def main():
    manifest = json.loads((EXTRA/"manifest.json").read_text())
    assert manifest["fullgraph"] and manifest["remaining_models"]
    assert manifest["main_batch"] == "20261208_114721_746682"
    assert (manifest["seed"], manifest["dynamic"], manifest["backend"]) == (0, 0, "ms_backend")
    for name, digest in manifest["hashes"].items():
        assert hashlib.sha256((HERE.parents[1]/name).read_bytes()).hexdigest() == digest, name
    metrics = {(r["workload"], r["config"]): r for r in read(HERE/"all-metrics.csv")
               if not r["workload"].startswith(("ops/", "subgraph/")) and r["config"] in CONFIGS}
    old = {(r["case"], r["config"]): r for r in read(HERE/"capture-cases.csv")
           if (r["case"], r["config"]) in metrics}
    audited = {(r["case"], r["config"]): r for r in read(HERE/"trace-mindir.csv")
               if (r["case"], r["config"]) in old}
    raw = read(EXTRA/"results.csv")
    assert manifest["jobs"] == [[r["case"], r["config"], "capture"] for r in raw]
    new = {(r["case"], r["config"]): r for r in raw}
    assert len(old) == 78 and len(new) == len(raw) == 336
    assert not old.keys() & new.keys() and old.keys() | new.keys() == metrics.keys()
    out = []
    for key, metric in metrics.items():
        case, cfg = key
        trace = cfg.startswith("trace")
        evidence = {}
        error = ""
        if key in old:
            r = old[key]
            batch = r["batch"]
            assert r["run_ok"] == "1" and (trace or r["fullgraph_ok"] == "1")
            if trace:
                evidence = audited[key]
        else:
            r = new[key]
            batch = EXTRA.name
            folder = EXTRA / r["directory"]
            e = json.loads((folder/"evidence.json").read_text())
            result = json.loads((folder/"result.json").read_text())
            assert (e["case"], e["config"], e["phase"]) == (*key, r["phase"])
            assert e["mindspore"] == manifest["mindspore"] == "2.8.0"
            assert result["status"] == r["status"] and r["status"] in ("ok", "failed")
            assert int(r["calls"]) == len(e["calls"])
            if r["status"] == "ok":
                assert e["phase"] == "complete" and len(e["calls"]) == (1 if trace else 3)
            else:
                assert e["phase"] == "forward_0" and not e["calls"]
                error = reason(r["reason"])
            if trace:
                files = list((folder/"graphs").rglob("*_validate_*.ir"))
                assert len(files) == int(r["validate_ir"]) == int(not error)
                if files:
                    assert e["calls"][0]["python_calls"] == 1
                    evidence = inspect_graph(files[0], len(e["inputs"]))
                    evidence["inputs"] = len(e["inputs"])
                else:
                    evidence = {"inputs": len(e["inputs"]), "result": "no_graph"}
        assert r["main_status"] == metric["status"] and r["main_speedup"] == metric["steady_speedup"]
        out.append(dict(case=case, config=cfg, batch=batch, main_status=r["main_status"],
                        steady_speedup=r["main_speedup"], phase=r["phase"], error=error,
                        fullgraph_ok="" if trace else int(not error),
                        audit=evidence.get("result", ""),
                        **{k:evidence.get(k,"") for k in ("inputs","ir","missing_args","fallback","value_ops")}))
    for cfg in CONFIGS:
        part = [r for r in out if r["config"] == cfg]
        assert len(part) == 69
        print(cfg, Counter((r["main_status"], r["audit"] or r["fullgraph_ok"]) for r in part))
    write("model-capture.csv", out)


if __name__ == "__main__":
    main()
