"""Recompute the paper's main aggregates from per-step timings, without an NPU."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from analyze import collect


def granularity(name):
    suite = name.split("/")[0]
    return "standard" if suite in {"torchbench", "timm", "huggingface"} else suite


def signature(log, returncode):
    if str(returncode) == "124":
        return "timeout"
    patterns = [
        ("GE backend does not support subgraph sink and heterogeneous", "multiple graph diagnostics"),
        ("don't support view inputs", "view input"),
        ("GenConvertor failed", "graph conversion"),
        ("expect a type, but got AbstractNegligible", "Cast dtype"),
        ("Not support [<class 'mindspore._c_expression.typing.Int'>] Int64", "arange Int64"),
        ("Function Embedding's input 1", "Embedding input"),
        ("output of range:1", "Trace argument index"),
    ]
    return next((label for marker, label in patterns if marker in log), "unclassified")


def main(batch):
    meta = json.loads((batch / "metadata.json").read_text())
    cases = defaultdict(dict)
    errors = Counter()
    for row in collect(batch):
        name, config = row["workload"], row["config"]
        if row["status"] == "failed":
            with (batch/name/"failures.csv").open() as f:
                rc = next(x["returncode"] for x in csv.DictReader(f) if x["config"] == config)
            errors[signature((batch/name/config/"run.log").read_text(errors="replace"), rc)] += 1
        elif row["status"] == "ok":
            cases[name][config] = row
        else:
            raise ValueError(f"Incomplete run: {name} {config}")
    aggregate = []
    for group in ("ops", "subgraph", "standard", "model"):
        workload = [n for n in meta["cases"] if granularity(n) == group]
        common = [n for n in workload if set(meta["configs"]) == set(cases[n])]
        for config in meta["configs"][1:]:
            successes = [cases[n][config] for n in workload if config in cases[n]]
            matched = [cases[n][config] for n in common]
            overhead = []
            threshold = []
            for n in common:
                base, jit = cases[n]["eager"], cases[n][config]
                extra = jit["first_ms"] - base["first_ms"]
                saving = base["steady_ms"] - jit["steady_ms"]
                overhead.append(extra)
                if extra > 0 and saving > 0:
                    threshold.append(math.ceil(extra/saving))
            aggregate.append(dict(group=group, config=config, planned=len(workload),
                completed=len(successes), matched=len(common),
                speedup_success=geometric_mean(x["steady_speedup"] for x in successes),
                speedup_matched=geometric_mean(x["steady_speedup"] for x in matched),
                accelerated=sum(x["steady_speedup"]>1 for x in matched),
                cumulative_100=geometric_mean(x["cumulative_speedup"] for x in matched),
                cumulative_wins=sum(x["cumulative_speedup"]>1 for x in matched),
                first_excess_median_ms=median(overhead), positive_excess=sum(h>0 for h in overhead),
                future_payback=len(threshold), within_1000=sum(k<=1000 for k in threshold)))
    return dict(batch=batch.name, failure_signatures=dict(errors), groups=aggregate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    print(json.dumps(main(parser.parse_args().batch), indent=2))
