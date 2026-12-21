"""Check fullgraph on paper workloads or the remaining model entries or profile three subgraphs and three models."""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

from profile_representative import MAIN_BATCH, PROFILE_STEPS, TIMING, artifacts, save
from workloads import ROOT

SCRIPT = Path(__file__).resolve()
METRICS = ROOT.parent / "TPDS-paper/representative/metrics.csv"
CONFIGS = [f"{m}_{l}" for m in ("ast", "bytecode", "trace") for l in ("O0", "O1")]
STAGES = ["timing", "cold", "steady", "ir"]


# Reuse the main benchmark timings. Collect only first-call and steady traces.
PROFILE_STAGES = ["cold", "steady"]
PROFILE_CASES = [
    "subgraph/resnet_block", "subgraph/mqa", "subgraph/cbam_block",
    "torchbench/resnet50", "torchbench/resnet152", "torchbench/speech_transformer",
]


def matrix():
    with METRICS.open() as stream:
        rows = list(csv.DictReader(stream))
    cases = list(dict.fromkeys(r["workload"] for r in rows))
    if (Counter(c.split("/")[0] for c in cases) != {"ops":13, "subgraph":13, "torchbench":13}
            or [(r["workload"], r["config"]) for r in rows] !=
            [(c, k) for c in cases for k in ["eager"] + CONFIGS]
            or any(".." in c or c.startswith("/") for c in cases)):
        raise ValueError("Expected 39 × 7 paper entries in metrics.csv")
    return cases, {(r["workload"], r["config"]): r for r in rows}


MODEL_TABLES = [METRICS.with_name(n) for n in
                ("all-metrics.csv", "capture-cases.csv", "trace-mindir.csv")]


def remaining_models():
    """Include even the configurations that failed in default timing mode."""
    from workloads import paper_cases

    def read(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))

    models = [w for w in paper_cases() if not w.startswith(("ops/", "subgraph/"))]
    baseline = {(r["workload"], r["config"]): r for r in read(MODEL_TABLES[0])}
    previous = {w for w in matrix()[0] if w.startswith("torchbench/")}
    if len(set(models)) != 69 or len(models) != 69 or not previous.issubset(models):
        raise ValueError("Expected 68 registered models and Qwen3 including the 13 paper models")
    strict = {(r["case"], r["config"]) for r in read(MODEL_TABLES[1])
              if r["fullgraph_ok"] in ("0", "1")}
    audited = {(r["case"], r["config"]) for r in read(MODEL_TABLES[2])
               if r["result"] in ("pass", "incomplete", "no_graph")}
    for w in models:
        for cfg in CONFIGS:
            if baseline[w, cfg]["status"] not in ("ok", "failed"):
                raise ValueError(f"Missing main timing status: {w} {cfg}")
            evidence = audited if cfg.startswith("trace_") else strict
            if ((w, cfg) in evidence) != (w in previous):
                raise ValueError(f"Unexpected capture coverage: {w} {cfg}")
    return [w for w in models if w not in previous], baseline


def perturb(x, variant, ms):
    """Change only the first data argument, including the four MoE token buckets."""
    import numpy as np
    if isinstance(x, (tuple, list)):
        return type(x)(perturb(v, variant, ms) for v in x)
    a = x.asnumpy()
    if a.dtype.kind in "iu":
        b = np.roll(a, variant, axis=-1)  # valid embedding IDs
    elif a.dtype.kind == "f":
        noise = np.random.default_rng(1700 + variant).standard_normal(a.shape)
        b = (a + 0.25 * noise).astype(a.dtype)
    else:
        raise TypeError(str(a.dtype))
    if np.array_equal(a, b):
        raise ValueError("Input perturbation did not change values")
    return ms.Tensor(b, dtype=x.dtype)


def capture(case, cfg, device, model_extension=False):
    import numpy as np
    import mindspore as ms
    from workloads import prepare
    from benchmark_models.performance.profile import summarize

    out = Path.cwd()
    state = dict(case=case, config=cfg, phase="prepare", calls=[])
    def checkpoint(phase):
        state["phase"] = phase
        save(out / "evidence.json", state)

    checkpoint("prepare")
    random.seed(0)
    np.random.seed(0)
    ms.set_seed(0)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=device)
    operator = case.startswith("ops/")
    forward, inputs, _, batch = prepare(case, 0, None, operator_only=operator)
    state["direct_op"] = operator
    mode, level = cfg.split("_")
    state.update(forward=forward.__qualname__, inputs=summarize(inputs), batch_size=batch,
                 mindspore=ms.__version__, module=ms.__file__)
    checkpoint("inputs")
    samples = [tuple(inputs)]
    if not model_extension or mode != "trace":
        samples.extend((perturb(inputs[0], i, ms), *inputs[1:]) for i in (1, 2))
    checkpoint("setup_ir")
    if not model_extension or mode == "trace":
        (out / "graphs").mkdir()
        ms.set_context(save_graphs=2, save_graphs_path=str(out / "graphs"))
    # Match the original JIT settings. Trace is assessed only via forward IR.
    checkpoint("jit")
    run = ms.jit(capture_mode=mode, jit_level=level, fullgraph=True,
                 dynamic=0, backend="ms_backend")(forward)
    for i, sample in enumerate(samples):
        checkpoint(f"forward_{i}")
        count = 0
        def observe(frame, event, arg):
            nonlocal count
            if event == "call" and frame.f_code is forward.__code__:
                count += 1
        print(f"PAPER30_CALL {i}", flush=True)
        previous = sys.getprofile()
        if mode == "trace":
            sys.setprofile(observe)
        try:
            run(*sample)
            ms.runtime.synchronize()
        finally:
            if mode == "trace":
                sys.setprofile(previous)
        state["calls"].append(dict(python_calls=count if mode == "trace" else None))
    checkpoint("complete")


def inspect_capture(out, cfg, model_extension=False):
    path = out / "evidence.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    calls = state.get("calls", [])
    graphs = sorted((out / "graphs").rglob("*.ir"))
    final = [p for p in graphs if re.fullmatch(r"\d+_execute_\d+\.ir", p.name)]
    markers = {}
    for f in final:
        hits = Counter(re.findall(r"PyExecute|PyInterpret", f.read_text(errors="replace")))
        markers[str(f.relative_to(out))] = dict(hits)
    rec = dict(phase=state.get("phase", "startup"), calls=len(calls), ir_count=len(graphs), execute_ir=len(final),
               fallback_hits=sum(sum(h.values()) for h in markers.values()))
    audit = dict(execute_ir=markers)
    if model_extension and cfg.startswith("trace"):
        audit["validate_ir"] = [str(p.relative_to(out)) for p in graphs
                                if re.fullmatch(r"\d+_validate_\d+\.ir", p.name)]
        rec["validate_ir"] = len(audit["validate_ir"])
    elif cfg.startswith("trace"):
        events = []
        with (out / "run.log").open(errors="replace") as log:
            for line in log:
                if line.startswith("PAPER30_CALL "):
                    events.append([])
                elif events and "[JIT_CACHE_DEBUG][TRACE]" in line:
                    events[-1].append(line.strip())
        counts = [c["python_calls"] for c in calls]
        reuse = len(events) == 3 and all(len(e) == 1 for e in events)
        if reuse:
            phases = [re.search(r"phase=(.+?) compile_only=", e[0]) for e in events]
            reuse = (all(phases) and len({m[1] for m in phases}) == 1
                     and "reuse=False" in events[0][0]
                     and all("reuse=True" in e[0] for e in events[1:]))
        audit.update(cache_events=events, python_calls=counts)
        rec.update(cache_reuse=reuse, python_calls="/".join(map(str, counts)),
                   graph_reused=bool(reuse and counts == [1, 0, 0]))
    save(out / "audit.json", audit)
    return rec


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(batch, jobs, records, baseline, model_extension=False):
    rows = []
    for case, cfg, stage in jobs:
        base = baseline[case, cfg]
        row = dict(case=case, config=cfg, stage=stage, main_status=base["status"],
                   main_speedup=base["steady_speedup"], status="pending")
        row.update(records.get((case, cfg, stage), {}))
        rows.append(row)
    write_csv(batch / "results.csv", rows)
    if jobs[0][2] != "capture":
        return
    groups = []
    suites = sorted({case.split("/")[0] for case, _, _ in jobs})
    for name in ["all", *suites]:
        for cfg in CONFIGS:
            part = [r for r in rows if r["config"] == cfg and
                    (name == "all" or r["case"].startswith(name + "/"))]
            if not part:
                continue
            ok = [r for r in part if r["status"] == "ok"]
            trace = cfg.startswith("trace")
            groups.append(dict(group=name, config=cfg, planned=len(part),
                pending=sum(r["status"] == "pending" for r in part),
                failed=sum(r["status"] == "failed" for r in part),
                timeout=sum(r["status"] == "timeout" for r in part),
                stage=jobs[0][2],
                pre_jit_failed=sum(r["status"] == "failed" and r.get("phase") in
                                   ("startup","prepare","inputs","reference","setup_ir") for r in part),
                jit_or_forward_failed=sum(r["status"] == "failed" and
                    (r.get("phase") == "jit" or r.get("phase", "").startswith("forward_")) for r in part),
                run_ok=len(ok), strict_run="NA" if trace else len(ok),
                trace_replay=sum(r["graph_reused"] for r in ok) if trace and not model_extension else "NA",
                execute_ir_found=sum(bool(r["execute_ir"]) for r in ok),
                fallback_flagged=sum(bool(r["fallback_hits"]) for r in ok),
                main_ok=sum(r["main_status"] == "ok" for r in part)))
    if model_extension:
        for group in groups:
            group.pop("trace_replay")
            group["trace_audit"] = "pending_review" if group["config"].startswith("trace_") else "NA"
            if group["trace_audit"] == "NA":
                group["execute_ir_found"] = group["fallback_flagged"] = "NA"
    write_csv(batch / "coverage.csv", groups)


def command(job, out, device):
    case, cfg, stage = job
    if stage == "timing":
        mode, level = ("ast", "O0") if cfg == "eager" else cfg.split("_")
        args = [str(TIMING), "--_worker", "--_model", case, "--_study", "compile",
                "--_config", cfg, "--_capture-mode", mode, "--_jit-level", level,
                "--_jit-enabled", str(cfg != "eager"), "--_fullgraph", "False", "--_out", str(out)]
    elif stage == "capture":
        args = [str(SCRIPT), "fullgraph", "--worker", case, cfg, stage]
    else:
        args = [str(ROOT / "profile_representative.py"), "--worker", case, cfg, stage]
    return [sys.executable, *args, "--device-id", str(device)]


def run_job(job, out, args, env):
    case, cfg, stage = job
    rec = dict(status="failed")
    with (out / "run.log").open("w") as log:
        cmd = command(job, out, args.device_id)
        if args.remaining_models:
            cmd.append("--remaining-models")
        proc = subprocess.Popen(cmd, env=env, cwd=out,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=args.timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            rec["status"] = "timeout"
        rec["returncode"] = proc.returncode
    if stage == "capture":
        rec.update(inspect_capture(out, cfg, args.remaining_models))
        if proc.returncode == 0 and rec["phase"] == "complete":
            rec["status"] = "ok"
    elif proc.returncode == 0:
        rec["files"] = artifacts(out, stage)
        rec["status"] = "ok"
    if rec["status"] != "ok":
        lines = (out / "run.log").read_text(errors="replace").splitlines()
        rec["reason"] = next((s[:350] for s in reversed(lines) if "Error:" in s or "Unsupported:" in s),
                             f'{rec["status"]} rc={proc.returncode}')
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["fullgraph", "profile"])
    parser.add_argument("--cases", nargs="+", help="ops, subgraph, model or exact workload IDs")
    parser.add_argument("--configs", nargs="+", choices=["eager"] + CONFIGS)
    parser.add_argument("--stages", nargs="+", choices=STAGES, help="profile only (default: cold steady)")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--resume", type=Path, help="batch directory, reuse original selection")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--remaining-models", action="store_true",
                        help="capture only the 56 models outside the original 13")
    args = parser.parse_args()
    if args.worker:
        capture(*args.worker[:2], args.device_id, args.remaining_models)
        return
    strict = args.study == "fullgraph"
    if args.remaining_models and not strict:
        parser.error("--remaining-models is for fullgraph only")
    cases, baseline = remaining_models() if args.remaining_models else matrix()
    if args.timeout <= 0 or args.device_id < 0:
        parser.error("invalid timeout or device")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed needs --resume")
    if strict and (args.stages or "eager" in (args.configs or [])):
        parser.error("fullgraph accepts only JIT configurations and no profiling stages")
    root = ROOT / ("fullgraph" if strict else "profiling")
    if args.resume:
        if args.cases or args.configs or args.stages:
            parser.error("--resume uses the saved matrix")
        batch = args.resume.resolve()
        manifest = json.loads((batch / "manifest.json").read_text())
        if batch.parent != root or manifest.get("study") != args.study or manifest["device"] != args.device_id:
            parser.error("study, directory or device differs")
        if manifest.get("remaining_models", False) != args.remaining_models:
            parser.error("resume with the original --remaining-models selection")
        jobs = [tuple(j) for j in manifest["jobs"]]
    else:
        selected = set()
        defaults = ["ops", "subgraph", "model"] if strict else PROFILE_CASES
        for key in args.cases or (cases if args.remaining_models else defaults):
            group = "torchbench" if key == "model" and not args.remaining_models else key
            matches = [c for c in cases if c == key or c.split("/")[0] == group]
            if not matches:
                parser.error(f"unknown case: {key}")
            selected.update(matches)
        configs = args.configs or (CONFIGS if strict else ["eager"] + CONFIGS)
        stages = ["capture"] if strict else args.stages or PROFILE_STAGES
        jobs = [(c, k, s) for c in cases if c in selected for k in dict.fromkeys(configs)
                for s in dict.fromkeys(stages) if not (k == "eager" and s == "ir")]
        batch = root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not jobs:
        parser.error("no matching jobs")
    if args.list:
        for job in jobs:
            print(*job)
        return
    env = os.environ.copy()
    build = env.get("MINDBENCH_MS_PACKAGE", "/home/ma-user/work/mindspore/build/package")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [build, str(ROOT), env.get("PYTHONPATH")]))
    env.update(PYTHONHASHSEED="0", MS_JIT_CACHE_DEBUG="1" if strict else "0")
    version = subprocess.check_output([sys.executable, "-c",
        "import mindspore as m, json;print(json.dumps([m.__version__,m.__file__]))"],
        env=env, text=True).strip().splitlines()[-1]
    release, module = json.loads(version)
    if release != "2.8.0":
        parser.error(f"expected MindSpore 2.8.0, found {release} at {module}")
    sources = [SCRIPT, ROOT / "paper39.py", METRICS, TIMING, TIMING.with_name("profile.py"), ROOT / "workloads.py",
               ROOT / "profile_representative.py"]
    sources += [f for name in ("ops", "subgraph", "common", "model") for f in (ROOT/name).rglob("*.py")]
    if args.remaining_models:
        sources.extend(MODEL_TABLES)
    hashes = {str(f.relative_to(ROOT.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    if args.resume:
        if (hashes != manifest["hashes"] or module != manifest["module"] or
                manifest["visible_devices"] != env.get("ASCEND_RT_VISIBLE_DEVICES")):
            parser.error("code, paper data or MindSpore installation changed; start a fresh batch")
    else:
        batch.mkdir(parents=True)
        save(batch/"manifest.json", dict(study=args.study, jobs=jobs, device=args.device_id,
             main_batch=MAIN_BATCH, python=sys.executable, mindspore=release, module=module,
             hashes=hashes, fullgraph=strict, backend="ms_backend", dynamic=0, seed=0,
             **({"remaining_models": True} if args.remaining_models else {}),
             **({} if strict else PROFILE_STEPS),
             timeout=args.timeout, visible_devices=env.get("ASCEND_RT_VISIBLE_DEVICES")))
        if shutil.which("npu-smi"):
            with (batch/"device.txt").open("w") as f:
                subprocess.run(["npu-smi", "info"], stdout=f, stderr=subprocess.STDOUT)
    print(f"Results: {batch}", flush=True)
    records = {}
    for job in jobs:
        result = batch.joinpath(*job, "result.json")
        if result.exists():
            records[job] = json.loads(result.read_text())
    summarize(batch, jobs, records, baseline, args.remaining_models)
    for i, job in enumerate(jobs, 1):
        if job in records and (not args.retry_failed or records[job]["status"] == "ok"):
            continue
        if shutil.disk_usage(batch).free < 10 * 1024**3:
            raise SystemExit("Less than 10 GiB free; free space and resume")
        out = batch.joinpath(*job)
        if out.exists():
            out.rename(out.with_name(out.name + ".previous_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
        out.mkdir(parents=True)
        print(f"[{i}/{len(jobs)}]", *job, flush=True)
        try:
            rec = run_job(job, out, args, env)
        except Exception as exc:
            (out/"driver_error.log").write_text(traceback.format_exc())
            rec = dict(status="failed", reason=str(exc)[:350], phase="driver")
        rec.update(directory=str(out.relative_to(batch)), timeout_seconds=args.timeout)
        save(out/"result.json", rec)
        records[job] = rec
        summarize(batch, jobs, records, baseline, args.remaining_models)
        if rec["status"] != "ok":
            print(f"  {rec['status']}: {out}", flush=True)
    print(dict(Counter(r["status"] for r in records.values())), batch, flush=True)
    return int(any(r["status"] != "ok" for r in records.values()))


if __name__ == "__main__":
    sys.exit(main())
