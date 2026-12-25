"""Rebuild Section 4.3.4 from archived CPU/NPU traces and independent benchmark timings."""
import json
from decimal import Decimal

from analyze_profile6 import BATCH, EVENTS, HERE, STEP, ns, read, union, write

MODEL_BATCH = BATCH.parent / "20261225_153700_206330"
CASES = {
    "subgraph/resnet_block": BATCH,
    "subgraph/cbam_block": BATCH,
    "huggingface/bart-base": MODEL_BATCH,
    "model/LLMs/qwen3": MODEL_BATCH,
}
CONFIGS = ["eager", "ast_O0", "ast_O1", "bytecode_O0", "bytecode_O1", "trace_O0", "trace_O1"]


def steps(batch, row):
    path = batch / row["trace"]
    windows, events = {}, []
    for event in json.loads(path.read_text(), parse_float=Decimal):
        if event.get("ph") != "X":
            continue
        name = event["name"]
        if match := STEP.fullmatch(name):
            start = ns(event["ts"])
            windows[int(match[1])] = start, start + ns(event["dur"])
        elif name == EVENTS["pi_run"] or name.startswith(EVENTS["frontend"]):
            start = ns(event["ts"])
            tag = "G" if name == EVENTS["pi_run"] else "F:" + name.split("::")[-1]
            events.append((start, start + ns(event["dur"]), tag))
    kernels = read(path.parent / "kernel_details.csv")
    assert sorted(windows) == list(range(2, 12))
    selected = sorted(windows, key=lambda i: (windows[i][1] - windows[i][0], i))[4]
    events.sort()
    for i, (start, end) in sorted(windows.items()):
        host = [(a, b, tag) for a, b, tag in events if start <= a < end]
        graphs = [(a, b) for a, b, tag in host if tag == "G"]
        front = [(a, b) for a, b, tag in host if tag != "G"]
        between = [(b, c) for (_, b), (c, _) in zip(graphs, graphs[1:])]
        assert all(b <= c for b, c in between)
        tasks = []
        for k in kernels:
            if int(k["Step ID"]) == i:
                a = ns(k["Start Time(us)"])
                b = a + ns(k["Duration(us)"])
                if a < end and b > start:
                    tasks.append((max(a, start), min(b, end)))
        # Gaps are the complement of the device task union within the first-to-last span.
        gaps = []
        first = last = min(tasks)[0]
        for a, b in sorted(tasks):
            if a > last:
                gaps.append((last, a))
            last = max(last, b)
        gap = union(gaps)
        assert last - first == union(tasks) + gap
        result = dict(batch=batch.name, case=row["case"], config=row["config"], step=i,
                      selected=int(i == selected), tasks=len(tasks), wall_ms=(end-start)/1e6,
                      pre_ms=(first-start)/1e6, device_ms=union(tasks)/1e6,
                      gap_ms=gap/1e6, post_ms=(end-last)/1e6, gap_share_pct=100*gap/(end-start),
                      frontend_count=len(front), pi_run_count="", graph_pairs_with_frontend="",
                      gap_during_graph_pct="", gap_between_graphs_pct="",
                      host_order_G_graph_F_frontend="".join(tag[0] for _, _, tag in host),
                      host_events=" | ".join(tag for _, _, tag in host))
        if row["config"].startswith("bytecode"):
            # Count a pair once if it encloses at least one complete PyNative front-end event.
            result["pi_run_count"] = len(graphs)
            result["graph_pairs_with_frontend"] = sum(
                any(b <= x and y <= c for x, y in front) for b, c in between)
            for label, intervals in [("during_graph", graphs), ("between_graphs", between)]:
                overlap = gap + union(intervals) - union(gaps + intervals)
                result[f"gap_{label}_pct"] = 100 * overlap / gap if gap else ""
        yield result


def main():
    metrics = {(r["workload"], r["config"]): r for r in read(HERE / "all-metrics.csv")}
    rows = []
    for case, batch in CASES.items():
        for cfg in CONFIGS:
            trace, = (batch / case / cfg / "steady").glob("profile/*/ASCEND_PROFILER_OUTPUT/trace_view.json")
            for d in steps(batch, dict(case=case, config=cfg, trace=trace)):
                d["benchmark_steady_ms"] = metrics[case, cfg]["steady_ms"]
                # Only the Bytecode paths are needed for the event-order audit.
                if not cfg.startswith("bytecode"):
                    d["host_events"] = d["host_order_G_graph_F_frontend"] = ""
                rows.append(d)
    assert len(rows) == len(CASES) * len(CONFIGS) * 10
    write("graph-break-steps.csv", rows)


if __name__ == "__main__":
    main()
