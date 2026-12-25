"""Extract the host event order and device gaps in Section 4.3.4 from archived profiles."""
import json
from decimal import Decimal

from analyze_profile6 import BATCH, EVENTS, HERE, STEP, ns, read, write

CASES = {"torchbench/alexnet", "subgraph/mqa", "subgraph/resnet_block", "subgraph/cbam_block"}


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
            events.append((ns(event["ts"]), "G" if name == EVENTS["pi_run"] else "F:" + name.split("::")[-1]))
    kernels = read(path.parent / "kernel_details.csv")
    for i, (start, end) in sorted(windows.items()):
        ordered = [tag for t, tag in sorted(events) if start <= t < end]
        sequence = "".join(tag[0] for tag in ordered)
        tasks = []
        for k in kernels:
            if int(k["Step ID"]) == i:
                a = ns(k["Start Time(us)"])
                b = a + ns(k["Duration(us)"])
                if a < end and b > start:
                    tasks.append((max(a, start), min(b, end)))
        # Only count intervals between disjoint components of the task union.
        gaps = []
        last = None
        for a, b in sorted(tasks):
            if last is not None and a > last:
                gaps.append(a - last)
            last = b if last is None else max(last, b)
        yield dict(case=row["case"], config=row["config"], step=i,
                   host_order_G_graph_F_frontend=sequence, host_events=" | ".join(ordered), tasks=len(tasks),
                   gap_ms=sum(gaps) / 1e6, gaps_ms_in_time_order=json.dumps([v / 1e6 for v in gaps]))


def main():
    rows = []
    for prefix, batch in [("profile3", BATCH.parent / "20261218_133502_286365"), ("profile6", BATCH)]:
        expected = {(x["case"], x["config"], int(x["step"])): x
                    for x in read(HERE / f"{prefix}-steps.csv") if x["stage"] == "steady"}
        for r in read(HERE / f"{prefix}-selected.csv"):
            if r["case"] not in CASES or r["stage"] != "steady":
                continue
            for d in steps(batch, r):
                ref = expected[d["case"], d["config"], d["step"]]
                assert d["tasks"] == int(ref["tasks"]) and d["gap_ms"] == float(ref["gap_ms"])
                for tag, field in [("G", "pi_run_count"), ("F", "frontend_count")]:
                    assert d["host_order_G_graph_F_frontend"].count(tag) == int(ref[field])
                rows.append(d)
    assert len(rows) == len(CASES) * 7 * 10
    write("graph-break-steps.csv", rows)


if __name__ == "__main__":
    main()
