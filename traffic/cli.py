"""Replay timestamped detections and export measured trajectories and headways."""
import argparse
import csv
import json
from dataclasses import asdict
from itertools import groupby
from pathlib import Path
from .core import Calibration, CrossingCounter, Detection, Tracker


def replay(input_csv, calibration, output_dir, line_x, max_gap=0.75, gate_m=3.0):
    tracker = Tracker(max_gap, gate_m)
    counter = CrossingCounter(line_x)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(input_csv, newline="") as source, (out / "trajectories.csv").open("w", newline="") as target:
        reader = csv.DictReader(source)
        if not {"time_s", "label", "x_px", "y_px"}.issubset(reader.fieldnames or []):
            raise ValueError("expected time_s,label,x_px,y_px columns")
        writer = csv.DictWriter(target, fieldnames=["track_id", "label", "t", "x", "y", "speed_mps"])
        writer.writeheader()
        for t, rows in groupby(reader, key=lambda r: float(r["time_s"])):
            detections = [Detection(r["label"], *calibration.project(float(r["x_px"]), float(r["y_px"])))
                          for r in rows if r["label"]]
            observations = tracker.update(t, detections)
            writer.writerows(asdict(o) for o in observations)
            counter.update(observations)
    with (out / "headways.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["time_s", "track_id", "label", "headway_s"])
        writer.writeheader()
        writer.writerows(counter.headways())
    return len(counter.events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("detections")
    p.add_argument("--calibration", required=True, help="JSON file containing image-to-meter homography")
    p.add_argument("--out", required=True)
    p.add_argument("--line-x", required=True, type=float)
    p.add_argument("--max-gap", type=float, default=0.75)
    p.add_argument("--gate-m", type=float, default=3.0)
    args = p.parse_args()
    with open(args.calibration) as f:
        calibration = Calibration(json.load(f))
    n = replay(args.detections, calibration, args.out, args.line_x, args.max_gap, args.gate_m)
    print(f"Exported trajectories and {n} forward crossing events to {args.out}")


if __name__ == "__main__":
    main()
