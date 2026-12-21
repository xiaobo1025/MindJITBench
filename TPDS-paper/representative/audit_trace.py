"""Audit first-forward Trace MindIR from the original and operator capture batches (no NPU)."""
import json
import re
from collections import Counter


def inspect_graph(path, n_inputs):
    ir = path.read_text()
    assert "# Total subgraphs: 1\n" in ir
    nodes = {}
    for key, op, args in re.findall(r"^  (%\d+)\(.*?\) = ([^(]+)\((.*)", ir, re.M):
        # Depend(value, order) may have a tuple literal as its first argument.
        args = args.split(" primitive_attrs:")[0].split(" cnode_attrs:")[0]
        if op == "Depend":
            args = args.rsplit(",", 1)[0]
        elif op == "UpdateState":
            args = ""
        nodes[key] = (op, re.findall(r"%para\d+_arg\d+\b|%\d+", args))
    root, = re.findall(r"^  Return\((%\d+)\)", ir, re.M)
    todo, seen, inputs = [root], set(), set()
    while todo:
        key = todo.pop()
        if key.startswith("%para"):
            inputs.add(int(key.split("_arg")[1]))
        elif key not in seen:
            seen.add(key)
            todo.extend(nodes[key][1])
    missing = sorted(set(range(n_inputs)) - inputs)
    ops = Counter(nodes[k][0].removeprefix("PrimFunc_") for k in seen)
    fallback = len(re.findall(r"\bPy(?:Execute|Interpret)\(", ir))
    return dict(ir=path.name, missing_args=" ".join(map(str, missing)), fallback=fallback,
                value_ops=" ".join(f"{k}:{ops[k]}" for k in sorted(ops)),
                result="incomplete" if missing or fallback else "pass")


def main():
    from analyze_fullgraph import BATCH, read, write, HERE
    rows = []
    for r in read(HERE/"capture-cases.csv"):
        if not r["config"].startswith("trace_"):
            continue
        folder = BATCH.parent/r["batch"]/r["case"]/r["config"]/"capture"
        e = json.loads((folder/"evidence.json").read_text())
        if r["case"].startswith("ops/"):
            assert e["direct_op"]
        count = len(e["inputs"])
        graphs = sorted((folder/"graphs").glob("*_validate_*.ir"))
        record = dict(case=r["case"], config=r["config"], batch=r["batch"], inputs=count)
        if graphs:
            assert len(graphs) == int(r["execute_ir"]) and e["calls"][0]["python_calls"] == 1
            record.update(inspect_graph(graphs[0], count))
        else:
            assert r["outcome"] == "embedding_error"
            record.update(result="no_graph")
        rows.append(record)
    assert len(rows) == 58
    # Keep the original table intact: it is a hashed input of the model study.
    write("trace-mindir.csv", rows)
    extra = BATCH.parent / "20261221_210223_986372"
    manifest = json.loads((extra/"manifest.json").read_text())
    raw = read(extra/"results.csv")
    assert manifest["jobs"] == [[r["case"], r["config"], "capture"] for r in raw]
    assert (manifest["mindspore"], manifest["seed"], manifest["dynamic"],
            manifest["backend"], manifest["fullgraph"]) == ("2.8.0", 0, 0, "ms_backend", True)
    ops = [r for r in rows if r["case"].startswith("ops/")]
    for r in raw:
        case, cfg = r["case"], r["config"]
        folder = extra/case/cfg/"capture"
        e = json.loads((folder/"evidence.json").read_text())
        assert (e["case"], e["config"], e["direct_op"]) == (case, cfg, True)
        assert r["status"] == "ok" and e["phase"] == "complete" and len(e["calls"]) == 3
        assert e["calls"][0]["python_calls"] == 1
        graph, = (folder/"graphs").glob("*_validate_*.ir")
        n = len(e["inputs"])
        ops.append(dict(case=case, config=cfg, batch=extra.name, inputs=n, **inspect_graph(graph, n)))
    expected = {(r["workload"], r["config"]) for r in read(HERE/"metrics.csv")
                if r["workload"].startswith("ops/") and r["workload"].endswith("/1024")
                and r["config"].startswith("trace_")}
    assert len(raw) == 20 and len(ops) == len(expected) == 26
    assert {(r["case"],r["config"]) for r in ops} == expected
    write("trace-ops1024.csv", sorted(ops, key=lambda r: (r["case"],r["config"])))


if __name__ == "__main__":
    main()
