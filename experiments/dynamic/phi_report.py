"""Extract Phi-4 strict diagnostics from original benchmark and isolated probes."""
import csv
import sys
from pathlib import Path

from report import describe, RUNS


def rows():
    batch = "20261221_153534_095609"
    base = RUNS.parents[1] / "fullgraph" / batch / "huggingface/Phi-4-mini-instruct"
    for level in ("O0", "O1"):
        log = base / ("bytecode_" + level) / "capture/run.log"
        text = log.read_text(errors="replace")
        assert "if seq_len > self.original_max_position_embeddings:" in text
        start = text.index("Unsupported: Reason: Data-dependent")
        yield dict(run=batch, case="phi4", level=level, variant="original", status="tensor_if",
                   must_be_call=text[:start].count("must be call"), pi_error=int("[ERROR] PI" in text),
                   checks=0)
    latest = {}
    for log in RUNS.glob("log.*"):
        with log.open(errors="replace") as stream:
            folder = Path(stream.readline().strip()).name
        if "_phi4_" not in folder and "_rope_" not in folder:
            continue
        r = describe(log)
        if not r or r["mode"] != "bytecode" or not r["strict"]:
            continue
        if r["status"] in ("error", "incomplete"):
            continue
        opts = ["case", "level", "variant", "precompute", "rope_reshape", "phi_path", "restore_if", "reverse"]
        key = tuple(r[k] for k in opts)
        if key in latest and latest[key]["run"] > r["run"]:
            continue
        text = log.read_text(errors="replace")
        latest[key] = {k: r[k] for k in opts + ["run", "status", "input_order", "checks", "max_abs", "exact_values"]}
        latest[key].update(must_be_call=text.count("must be call"), pi_error=int("[ERROR] PI" in text))
    yield from sorted(latest.values(), key=lambda r: r["run"])


if __name__ == "__main__":
    fields = "run case level variant precompute rope_reshape phi_path restore_if reverse status must_be_call pi_error checks input_order max_abs exact_values"
    writer = csv.DictWriter(sys.stdout, fields.split(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows())
