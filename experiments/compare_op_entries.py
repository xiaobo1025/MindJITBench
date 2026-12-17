"""Time direct operators and reuse the paper baseline unless --paired is set (fullgraph=False)."""
import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from paper30 import MAIN_BATCH, CONFIGS, METRICS, ROOT, matrix, perturb, save, write_csv
from paper_outputs import compare, snapshot

SCRIPT = Path(__file__).resolve()
OUTPUT = ROOT / "entry_performance"
ENTRIES = ("wrapped", "direct")


def worker(case, cfg, entry, device):
    import numpy as np
    import mindspore as ms
    from workloads import prepare

    random.seed(0)
    np.random.seed(0)
    ms.set_seed(0)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=device)
    forward, inputs, _, _ = prepare(case, 0, None)
    if entry == "direct":
        forward = inspect.getclosurevars(forward).nonlocals["op"]
    run = forward
    if cfg != "eager":
        mode, level = cfg.split("_")
        run = ms.jit(capture_mode=mode, jit_level=level, dynamic=0, fullgraph=False,
                     backend="ms_backend")(forward)
    save(Path("entry.json"), dict(case=case, config=cfg, entry=entry, forward=forward.__qualname__,
         inputs=[(list(x.shape), str(x.dtype)) for x in inputs], module=ms.__file__))
    durations = []
    ms.runtime.synchronize()
    for _ in range(100):
        start = time.perf_counter_ns()
        run(*inputs)
        ms.runtime.synchronize()
        durations.append((time.perf_counter_ns() - start) / 1e6)
    write_csv(Path("step_raw.csv"), [dict(step_id=i, duration_ms=t)
                                    for i, t in enumerate(durations)])
    # Save post-timing outputs for comparison with the independent eager process.
    for i in range(3):
        x = inputs[0] if not i else perturb(inputs[0], i, ms)
        y = run(x, *inputs[1:])
        ms.runtime.synchronize()
        arrays = snapshot(y)
        if not isinstance(arrays, tuple):
            arrays = (arrays,)
        np.savez(f"x{i}.npz", *arrays)


def load_outputs(folder):
    import numpy as np
    results = []
    for i in range(3):
        with np.load(folder/f"x{i}.npz", allow_pickle=False) as data:
            results.append(tuple(data[k] for k in data.files))
    return results


def read_times(folder):
    with (folder/"step_raw.csv").open() as f:
        rows = list(csv.DictReader(f))
    times = [float(r["duration_ms"]) for r in rows]
    if ([int(r["step_id"]) for r in rows] != list(range(100)) or
            not all(math.isfinite(t) and t > 0 for t in times)):
        raise ValueError(f"Invalid timing data: {folder}")
    return times[0], statistics.mean(sorted(times[20:])[20:60])


def plan(ops, configs, rounds, paired=False):
    for n in range(rounds):
        for i, case in enumerate(ops):
            for j, cfg in enumerate(configs):
                order = ENTRIES if (i+j+n)%2 == 0 else ENTRIES[::-1]
                for entry in (order if paired else ("direct",)):
                    yield f"round_{n+1:02}", case, cfg, entry


def summarize(batch, jobs):
    rows, pairs = {}, []
    for job in jobs:
        rnd, case, cfg, entry = job
        folder = batch.joinpath(*job)
        r = dict(round=rnd, case=case, config=cfg, entry=entry, status="pending")
        rows[job] = r
        if not (folder/"result.json").exists():
            continue
        r.update(json.loads((folder/"result.json").read_text()))
        if r["status"] != "ok":
            continue
        first, steady = read_times(folder)
        r.update(first_ms=first, steady_ms=steady)
        base = rows[rnd,case,"eager",entry]
        if base["status"] != "ok":
            continue
        ref = load_outputs(batch/rnd/case/"eager"/entry)
        got = load_outputs(folder)
        checks = [compare(a,b) for a,b in zip(ref,got)]
        distinct = all(not compare(ref[a],ref[b])["passed"] for a,b in ((0,1),(0,2),(1,2)))
        save(folder/"numerics.json", dict(samples=checks, distinct=distinct))
        r.update(fixed_ok=checks[0]["passed"], changed_ok=all(x["passed"] for x in checks[1:]),
                 distinct=distinct, steady_speedup=base["steady_ms"]/steady,
                 extra_first_ms=first-base["first_ms"])
    baseline = matrix()[1]
    for rnd,case,cfg,entry in jobs:
        if entry != "direct":
            continue
        d = rows[rnd,case,cfg,"direct"]
        w = rows.get((rnd,case,cfg,"wrapped"))
        paired = w is not None
        if not paired:
            old = baseline[case,cfg]
            w = dict(status=old["status"])
            if w["status"] == "ok":
                for key in ("first_ms","steady_ms","steady_speedup"):
                    w[key] = float(old[key])
        r = dict(round=rnd,case=case,config=cfg,wrapped_source=batch.name if paired else MAIN_BATCH,
                 wrapped_status=w["status"],direct_status=d["status"])
        pairs.append(r)
        if w["status"] != "ok" or d["status"] != "ok":
            continue
        r.update(wrapped_first_ms=w["first_ms"],direct_first_ms=d["first_ms"],
                 wrapped_steady_ms=w["steady_ms"],direct_steady_ms=d["steady_ms"],
                 wrapped_over_direct=w["steady_ms"]/d["steady_ms"],
                 saved_us=(w["steady_ms"]-d["steady_ms"])*1000)
        if "steady_speedup" in w and "steady_speedup" in d:
            r.update(wrapped_speedup=w["steady_speedup"],direct_speedup=d["steady_speedup"],
                     wrapped_fixed_ok=w.get("fixed_ok",""),direct_fixed_ok=d["fixed_ok"],
                     wrapped_changed_ok=w.get("changed_ok",""),direct_changed_ok=d["changed_ok"],
                     direct_verified=d["fixed_ok"] and d["changed_ok"] and d["distinct"])
            if paired:
                r["verified"] = r["direct_verified"] and w["fixed_ok"] and w["changed_ok"] and w["distinct"]
    write_csv(batch/"results.csv",list(rows.values()))
    write_csv(batch/"pairs.csv",pairs)
    return sum(r["status"]!="ok" for r in rows.values()), sum(r.get("verified",r.get("direct_verified")) is False for r in pairs)


def execute(folder, job, env, device, timeout):
    cmd = [sys.executable,str(SCRIPT),"--worker",*job[1:],"--device-id",str(device)]
    with (folder/"run.log").open("w") as log:
        proc = subprocess.Popen(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
            if isinstance(exc,KeyboardInterrupt):
                raise
            return dict(status="timeout",returncode=proc.returncode)
    if rc:
        return dict(status="failed",returncode=rc)
    read_times(folder)
    load_outputs(folder)
    return dict(status="ok",returncode=rc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired",action="store_true",help="also remeasure wrapped entries")
    parser.add_argument("--ops", nargs="+", help="operator names, e.g. relu transpose")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, help="eager is always included")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--device-id",type=int,default=0)
    parser.add_argument("--timeout",type=int,default=900)
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--retry-failed",action="store_true")
    parser.add_argument("--summarize",type=Path)
    parser.add_argument("--worker",nargs=3,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(*args.worker,args.device_id)
    if args.timeout<=0 or args.rounds<1 or args.device_id<0:
        parser.error("invalid timeout, rounds or device")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    available = {c.split("/")[1]:c for c in matrix()[0] if c.startswith("ops/")}
    if args.resume or args.summarize:
        if args.paired or args.ops or args.configs or args.rounds!=1 or (args.resume and args.summarize):
            parser.error("select one existing batch without new matrix arguments")
        batch = (args.resume or args.summarize).resolve()
        if batch.parent!=OUTPUT:
            parser.error("use an entry_performance batch")
        meta = json.loads((batch/"manifest.json").read_text())
        args.paired = meta.get("paired",True)
        ops, configs, rounds = meta["ops"],meta["configs"],meta["rounds"]
        if not set(ops)<=set(available.values()) or not set(configs)<=set(["eager"]+CONFIGS):
            parser.error("invalid saved matrix")
    else:
        if args.ops and not set(args.ops)<=set(available):
            parser.error("choose from "+", ".join(available))
        ops = [v for k,v in available.items() if not args.ops or k in args.ops]
        configs = ["eager"]+[k for k in CONFIGS if not args.configs or k in args.configs]
        rounds = args.rounds
        batch = OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    jobs = list(plan(ops,configs,rounds,args.paired))
    if args.list:
        for job in jobs:
            print(*job)
        return
    if not args.summarize:
        env = os.environ.copy()
        build = env.get("MINDBENCH_MS_PACKAGE","/home/ma-user/work/mindspore/build/package")
        env["PYTHONPATH"] = os.pathsep.join(filter(None,[build,str(ROOT),env.get("PYTHONPATH")]))
        env.update(PYTHONHASHSEED="0",MS_JIT_CACHE_DEBUG="0")
        probe = "import json,mindspore as m;print(json.dumps([m.__version__,m.__file__]))"
        version,module = json.loads(subprocess.check_output([sys.executable,"-c",probe],
                                     env=env,text=True).strip().splitlines()[-1])
        if version!="2.8.0":
            parser.error(f"expected MindSpore 2.8.0, got {version}")
        sources = [SCRIPT,METRICS,ROOT/"workloads.py",ROOT/"paper30.py",ROOT/"paper_outputs.py"]
        sources += [ROOT/Path(c).parent/"workload.py" for c in ops]
        manifest = dict(paired=args.paired,wrapped_source="same_batch" if args.paired else MAIN_BATCH,ops=ops,configs=configs,rounds=rounds,device=args.device_id,seed=0,
            fullgraph=False,steps=100,steady_start=20,python=sys.executable,mindspore=version,
            module=module,visible_devices=env.get("ASCEND_RT_VISIBLE_DEVICES"),
            hashes={p.name if p.name!="workload.py" else str(p.relative_to(ROOT)):
                    hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        if args.resume:
            if manifest!=meta:
                parser.error("environment, device or sources changed; start a new batch")
        else:
            batch.mkdir(parents=True)
            save(batch/"manifest.json",manifest)
            if shutil.which("npu-smi"):
                with (batch/"device.txt").open("w") as log:
                    subprocess.run(["npu-smi","info"],stdout=log,stderr=subprocess.STDOUT)
        print("Results:",batch,flush=True)
        for i,job in enumerate(jobs,1):
            folder = batch.joinpath(*job)
            result = folder/"result.json"
            if result.exists() and (not args.retry_failed or json.loads(result.read_text())["status"]=="ok"):
                continue
            if folder.exists():
                folder.rename(folder.with_name(folder.name+".previous_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
            folder.mkdir(parents=True)
            print(f"[{i}/{len(jobs)}]",*job,flush=True)
            try:
                rec = execute(folder,job,env,args.device_id,args.timeout)
            except (OSError,ValueError,KeyError) as exc:
                rec = dict(status="failed",reason=str(exc))
            save(result,rec)
            if rec["status"]!="ok":
                print(rec,folder/"run.log",flush=True)
    failed, flagged = summarize(batch,jobs)
    print(f"{len(jobs)} jobs; failed or pending: {failed}; flagged pairs: {flagged}; {batch}")
    return int(bool(failed or flagged))


if __name__=="__main__":
    sys.exit(main())
