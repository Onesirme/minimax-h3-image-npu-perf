"""Run from the AIPerf job directory with one or more job names."""
import csv
import datetime
import json
import re
from pathlib import Path
from statistics import mean
import sys


def pixels(path):
    return {r["case"]: r["rgb"] for r in json.loads((path / "verified.json").read_bytes())}


def measure(tag, reference):
    lengths = []
    intervals = []
    runs = sorted(Path(tag).glob("run*-c1"))
    for run in runs:
        raw = json.loads((run / "artifacts/outputs.json").read_bytes())["data"]
        elapsed = [(x["request_end_ns"] - x["request_start_ns"]) / 1e9 for x in raw]
        assert len(elapsed) == 2 and len(reference) == 2
        assert pixels(run) == reference, f"RGB mismatch in {run}"
        intervals.extend((x["request_start_ns"] / 1e9, x["request_end_ns"] / 1e9) for x in raw)
        lengths.extend(elapsed)
        print(run, [round(t, 4) for t in elapsed], "mean", round(mean(elapsed), 5), "equal RGB")
    with open(tag + "-hbm.csv") as f:
        samples = list(csv.DictReader(f))
    def during(sample):
        # metrics.py uses the A3 container's UTC clock without a suffix.
        t = datetime.datetime.fromisoformat(sample["time"]).replace(tzinfo=datetime.timezone.utc).timestamp()
        return any(start <= t and t + 1 <= end for start, end in intervals)
    inner = list(filter(during, samples))
    engines = [float(x) for x in re.findall(r"\[OmniTiming\].*?engine=([\d.]+)s",
                                             (Path(tag) / "server.log").read_text(encoding="utf-8", errors="replace"))]
    assert len(engines) == 1 + len(lengths)
    print("warmup", engines[0], "mean engine", round(mean(engines[1:]), 5))
    print(tag, "mean", round(mean(lengths), 6), "request samples", len(inner))
    for key in ("die0_mib", "die1_mib", "rss_mib"):
        print(key, "GiB peak full/request", *(round(max(int(r[key]) for r in rows) / 1024, 3)
                                               for rows in [samples, inner]))


if __name__ == "__main__":
    for job in sys.argv[1:]:
        measure(job, pixels(Path("single8/run1-c1")))
