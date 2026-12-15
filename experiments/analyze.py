"""Rebuild paired metrics from saved step timings without importing MindSpore."""
import argparse
import csv
import json
import statistics
from pathlib import Path


def collect(batch):
    meta = json.loads((batch / "metadata.json").read_text())
    for case in meta["cases"]:
        failures = batch / case / "failures.csv"
        failed_configs = set()
        if failures.is_file():
            with failures.open() as stream:
                failed_configs = {entry["config"] for entry in csv.DictReader(stream)}
        baseline = None
        for config in meta["configs"]:
            file = batch / case / config / "step_raw.csv"
            row = {"workload": case, "config": config}
            if config in failed_configs or not file.is_file():
                yield dict(row, status="failed" if config in failed_configs else "pending")
                continue
            with file.open() as stream:
                steps = list(csv.DictReader(stream))
            if [int(s["step_id"]) for s in steps] != list(range(meta["steps"])):
                raise ValueError(f"Incomplete or unordered steps in {file}")
            times = [float(s["duration_ms"]) for s in steps]
            steady = sorted(times[meta["steady_start"]:])
            trim = len(steady) // 4
            latency = statistics.mean(steady[trim:len(steady)-trim])
            total = sum(times)
            if config == "eager":
                baseline = latency, total
            row.update(status="ok", first_ms=times[0], steady_ms=latency, total_ms=total)
            if baseline:
                row.update(steady_speedup=baseline[0]/latency, cumulative_speedup=baseline[1]/total)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    batch = parser.parse_args().batch
    rows = list(collect(batch))
    output = batch / "paired_metrics.csv"
    with output.open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["workload","config","status","first_ms","steady_ms",
                                                    "total_ms","steady_speedup","cumulative_speedup"])
        writer.writeheader()
        writer.writerows(rows)
    print(output)
