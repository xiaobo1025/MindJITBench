"""Launch the case-study batch serially. Never writes to the primary experiment."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CASES = {"bart-base": ("bytecode", "AAAAAAAAAA"), "guard": ("trace", "AABBCDDBAA"),
         "biogpt": ("ast", "AABBCCBBAA")}


def matrix(device):
    for case, (frontend, order) in CASES.items():
        def job(variant, mode=frontend, level="O0", reverse=False):
            pattern = "DDCBBAABCD" if reverse else order
            return dict(case=case, variant=variant, mode=mode, level=level,
                        schedule=pattern*10, reverse=reverse, seed=0, device=device)
        yield job("original", "eager")
        for level, versions in [("O0", ("original", "fixed")), ("O1", ("fixed", "original"))]:
            for variant in versions:
                yield job(variant, level=level)
        if case == "bart-base":
            yield job("logs")
            yield job("guard")
        elif case == "guard":
            for variant in ("original", "fixed"):
                yield job(variant, reverse=True)
        yield job("fixed", "eager")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    batch = (args.resume.resolve() if args.resume else
             HERE / "runs" / datetime.now().strftime("paired_%Y%m%d_%H%M%S"))
    assert batch.parent == HERE / "runs"
    batch.mkdir(parents=True, exist_ok=bool(args.resume))
    jobs = list(matrix(args.device))
    plan = json.dumps(jobs, indent=2)
    if args.resume:
        assert (batch/"plan.json").read_text() == plan
    else:
        (batch/"plan.json").write_text(plan)
        (batch/"npu.txt").write_text(subprocess.check_output(["npu-smi","info"], text=True))
        (batch/"sources.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in HERE.glob("*.py")}, indent=2))
    print(batch, flush=True)
    for i, job in enumerate(jobs):
        out = batch / f"{i:02d}"
        if (out/"exit").exists():
            continue
        out.mkdir(exist_ok=False)
        (out/"job.json").write_text(json.dumps(job, indent=2))
        print(datetime.now(), i, job["case"], job["mode"], job["level"], job["variant"], flush=True)
        with (out/"run.log").open("w") as f:
            try:
                status = subprocess.run([sys.executable, "-B", "-u", str(HERE/"paired_worker.py")],
                            cwd=out, stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
            except subprocess.TimeoutExpired:
                status = 124
        (out/"exit").write_text(str(status))
        print("exit", status, flush=True)
        if job["variant"]=="original" and job["mode"]=="eager" and status:
            raise RuntimeError("Missing reference, see " + str(out))


if __name__ == "__main__":
    main()
