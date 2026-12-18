"""Rebuild the 910B1 six-workload timeline evidence from the paper30 exports."""
import csv
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BATCH = HERE.parents[1] / "experiments/profiling/20261217_145527_357860"
STEP = re.compile(r"Python::PythonObserved::ProfilerStep#(\d+)")
EVENTS = {
    "compiler": "Compiler::Compiler::Compiler",
    "infer": "Compiler::type_inference::AbstractAnalyze",
    "capture": "Capture::CaptureProcess::PIJitCapture",
    "ge": "Ascend::CompileGraph::GeCompileGraph_",
    "compile_graph": "Runtime::CompileGraph::CompileGraphs",
    "opcompile": "AscendCL@opCompile",
    "guard": "Capture::CaptureGuard::PIJitGuard",
    "pi_run": "Capture::CaptureRunGraph::PIJitRunGraph",
    "run": "RunGraph", "numpy": "Asnumpy",
    "store": "RuntimeFramework::PreLaunch::PrepareStoreData",
    "prelaunch": "RuntimeFramework::PreLaunch::",
    "frontend": "PynativeFramework::PyNativeFrontendTask::",
    "output": "GraphExecutorPy::OutputProcess::",
    "launch": "Kernel::KernelLaunch::",
}


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ns(us):
    return int(Decimal(str(us))*1000)


def union(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        total += max(0, b-max(a, end))
        end = max(end, b)
    return total


def parse(case, cfg, stage, batch=BATCH):
    folder = batch/case/cfg/stage
    trace, = folder.glob("profile/*/ASCEND_PROFILER_OUTPUT/trace_view.json")
    path = trace.parent
    spans = defaultdict(list)
    windows = {}
    for e in json.loads(trace.read_text()):
        if e.get("ph") != "X":
            continue
        name = e["name"]
        if m := STEP.fullmatch(name):
            i = int(m[1])
            assert i not in windows
            windows[i] = ns(e["ts"]), ns(e["dur"])
            continue
        if not name.startswith(("Compiler::","Capture::","Ascend::","Runtime::","AscendCL@opCompile",
                                "RunGraph","Asnumpy","RuntimeFramework::PreLaunch","PynativeFramework::PyNativeFrontendTask",
                                "GraphExecutorPy::OutputProcess", "Kernel::KernelLaunch::")):
            continue
        for k, label in EVENTS.items():
            if name == label or (label.endswith(("_", "::")) and name.startswith(label)):
                t = ns(e["ts"])
                spans[k].append((t, t+ns(e["dur"])))
    assert sorted(windows) == ([0] if stage=="cold" else list(range(2,12)))
    kernels = read(path/"kernel_details.csv")
    ops = read(path/"op_statistic.csv")
    apis = read(path/"api_statistic.csv")
    times = {int(r["Step"]):r for r in read(path/"step_trace_time.csv")}
    assert windows.keys() == times.keys()
    durations = sorted(d for t,d in windows.values())
    chosen = sorted(windows, key=lambda i:(windows[i][1], i))[(len(windows)-1)//2]
    summary = dict(trace=trace.relative_to(batch), csv_tasks=len(kernels),
                   op_count=sum(int(r["Count"]) for r in ops),
                   top_op=max(ops,key=lambda r:float(r["Total Time(us)"]))["OP Type"],
                   api_stream_sync=sum(int(r["Count"]) for r in apis if r["API Name"]=="StreamSynchronize"),
                   api_opcompile_ms=sum(ns(r["Time(us)"]) for r in apis if r["API Name"]=="opCompile")/1e6)
    assert summary["op_count"] == len(kernels)
    for i,(t,d) in sorted(windows.items()):
        end = t+d
        tasks = []
        raw_tasks = []
        outside = 0
        types = Counter()
        sequence = []
        move = 0
        for r in kernels:
            if int(r["Step ID"]) != i:
                continue
            a = ns(r["Start Time(us)"])
            b = a+ns(r["Duration(us)"])
            raw_tasks.append((a,b))
            if b<=t or a>=end:
                outside += 1
                continue
            a,b = max(t,a),min(end,b)
            tasks.append((a,b))
            types[r["Type"]] += 1
            sequence.append((a,r["Type"]))
            if r["Type"]=="TensorMove":
                move += b-a
        left, right = min(tasks)[0], max(b for a,b in tasks)
        busy = union(tasks)
        order = [name for _,name in sorted(sequence)]
        row = dict(case=case,config=cfg,stage=stage,step=i,selected=int(i==chosen),
                   wall_ms=d/1e6,tasks=len(tasks),outside=outside,pre_ms=(left-t)/1e6,device_ms=busy/1e6,
                   gap_ms=(right-left-busy)/1e6,post_ms=(end-right)/1e6,
                   computing_ms=ns(times[i]["Computing"])/1e6,
                   kernel_types=json.dumps(types,sort_keys=True),move_ms=move/1e6,
                   bn_four_moves=sum(order[j+1:j+5]==["TensorMove"]*4 for j,k in enumerate(order) if k=="BNInfer"))
        for k in EVENTS:
            clips = [(max(t,a),min(end,b)) for a,b in spans[k] if a<end and b>t]
            row[k+"_count"] = len(clips)
            row[k+"_ms"] = union(clips)/1e6
            if k == "store":
                row["store_before_first_ms"] = union((a,min(b,left)) for a,b in clips if a<left)/1e6
        assert ns(times[i]["Computing"]) in (busy, union(raw_tasks))
        if batch == BATCH:
            assert ns(times[i]["Computing"]) == busy
        else:
            row["clipped_ns"] = union(raw_tasks)-busy
            for key in ("numpy","guard","opcompile","capture","compiler","run"):
                for side,x,y in [("before",t,left),("after",right,end),("between",left,right)]:
                    clips = [(max(x,a),min(y,b)) for a,b in spans[key] if a<y and b>x and y>x]
                    row[f"{key}_{side}_ms"] = union(clips)/1e6
            row["numpy_starts_ms"] = json.dumps(sorted((a-t)/1e6 for a,b in spans["numpy"] if t<=a<end))
            row["numpy_after_run"] = sum(a>=b0 and a<end for a,b in spans["numpy"]
                                         for a0,b0 in spans["run"] if t<=a0<end)
        yield row, dict(**row,min_ms=durations[0]/1e6,median_ms=median(durations)/1e6,
                        max_ms=durations[-1]/1e6,**summary)


def main(batch=BATCH, prefix="profile6", cases=6):
    jobs = read(batch/"results.csv")
    assert len(jobs)==cases*14 and all(r["status"]=="ok" for r in jobs)
    metrics = {(r["workload"],r["config"]):r for r in read(HERE/"metrics.csv")}
    steps, selected = [], []
    for job in jobs:
        key = job["case"],job["config"]
        pairs = list(parse(*key,job["stage"],batch))
        assert sum(r["tasks"]+r["outside"] for r,s in pairs)==pairs[0][1]["csv_tasks"]
        assert abs(sum(r["opcompile_ms"] for r,s in pairs)-pairs[0][1]["api_opcompile_ms"]) < .001
        for r,s in pairs:
            steps.append(r)
            if r["selected"]:
                s["main_ms"] = metrics[key]["first_ms" if r["stage"]=="cold" else "steady_ms"]
                selected.append(s)
    assert len(steps)==cases*77 and len(selected)==cases*14
    write(prefix+"-steps.csv",steps)
    write(prefix+"-selected.csv",selected)


if __name__=="__main__":
    main()
