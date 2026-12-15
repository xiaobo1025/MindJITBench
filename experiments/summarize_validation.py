"""Reduce independent repeat pairs and diagnostic profiles. No accelerator required."""
import argparse
import csv
import json
import math
import re
from itertools import accumulate
from pathlib import Path
from statistics import mean, median

from validate_paper import QWEN, TKE


def timings(folder, expected):
    with (folder/"step_raw.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step_id"]) for r in rows] == list(range(expected))
    return [float(r["duration_ms"]) for r in rows]


def trimmed(times):
    ordered = sorted(times)
    trim = len(times)//4
    return mean(ordered[trim:len(times)-trim])


def pair_stats(folder, case, config, steps):
    p, j = [timings(folder/case/c, steps) for c in ("eager", config)]
    delta = [b-a for a,b in zip(accumulate(p), accumulate(j))]
    # Estimate using the original 100-call observation window only.
    ps, js = trimmed(p[20:100]), trimmed(j[20:100])
    h, d = j[0]-p[0], ps-js
    positive = [i+1 for i, debt in enumerate(delta) if debt>0]
    sustained = 1+max(positive,default=0)
    return dict(pair=folder.name, case=case, horizon=steps, excess_first_s=h/1000,
                eager_ms=ps, jit_ms=js, speedup=ps/js,
                predicted_total=1+math.ceil(h/d) if h>0 and d>0 else None,
                anchored_total=100+math.ceil(delta[99]/d) if delta[99]>0 and d>0 else None,
                first_catchup_total=next((i+1 for i,x in enumerate(delta) if x<=0),None),
                sustained_total=sustained if sustained<=steps else None,
                delta_100_s=delta[99]/1000, final_delta_s=delta[-1]/1000)


def profile_steps(folder):
    (trace,) = folder.glob("profile/**/ASCEND_PROFILER_OUTPUT/trace_view.json")
    events = json.loads(trace.read_text())
    windows = {int(m[1]):(float(e["ts"]), float(e["dur"])) for e in events
               if (m:=re.search(r"ProfilerStep#(\d+)$",e.get("name",""))) and e.get("ph")=="X"}
    with trace.with_name("kernel_details.csv").open() as stream:
        kernels = list(csv.DictReader(stream))
    summary = []
    for number, (start, duration) in sorted(windows.items()):
        # Server-side profile timestamps in both exports are on a microsecond clock.
        intervals = []
        for row in kernels:
            t = float(row["Start Time(us)"])
            length = float(row["Duration(us)"])
            if start <= t and t+length <= start+duration:
                intervals.append((t,t+length))
        if not intervals:
            continue
        intervals.sort()
        end = intervals[0][0]
        busy = 0.
        for begin, finish in intervals:
            busy += max(0., finish-max(end,begin))
            end = max(end,finish)
        span = end-intervals[0][0]
        summary.append(dict(step=number,wall_ms=duration/1000, tasks=len(intervals),
            pre_ms=(intervals[0][0]-start)/1000, device_union_ms=busy/1000,
            gap_ms=(span-busy)/1000, post_ms=(start+duration-end)/1000))
    return summary


def summarize(batch):
    repeats, profiles = [], []
    for folder in sorted(batch.glob("pair*")):
        for args in ((QWEN,"ast_O1",750),(TKE,"bytecode_O0",100)):
            repeats.append(pair_stats(folder,*args))
    for check in sorted(batch.glob("profile/*/*/*/numerics.json")):
        steps = profile_steps(check.parent)
        profiles.append(dict(workload=str(check.parent.relative_to(batch/"profile")),steps=steps,
                             checks=json.loads(check.read_text())))
    return dict(batch=batch.name, repeats=repeats, profiles=profiles)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch",type=Path)
    batch=parser.parse_args().batch
    results=summarize(batch)
    (batch/"validation.json").write_text(json.dumps(results,indent=2)+"\n")
