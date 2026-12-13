# Urban Traffic Flow Analysis

[![Trajectory checks](https://github.com/bhavana301/Urban-Traffic-Flow-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/bhavana301/Urban-Traffic-Flow-Analysis/actions/workflows/ci.yml)

Vehicle trajectories from road video, with metric-space association and crossing-based traffic measurements. Originally a B.Tech research project at IIT Guwahati studying mixed traffic, including auto-rickshaws.

## Architecture

```
Video / detector weights → timestamped detections (bottom-center points)
                        → image-to-road homography
                        → class-aware global assignment + motion prediction
                        → observed trajectories → speed & crossing headway
```

The trajectory core is independent of the detector and can be replayed with a small CSV fixture. Global bipartite assignment prevents two detections from inheriting the same identity; class and distance gates reject incompatible matches. A constant-velocity predictor bridges short occlusions without emitting invented measurements. Speed uses displacement between observed positions divided by elapsed time.

## Run the reproducible example

Python 3.10+.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m traffic.cli examples/detections.csv --calibration examples/calibration.json --out outputs --line-x 3
```

Outputs: `trajectories.csv` (track ID, class, seconds, meters, meters/second) and `headways.csv` (interpolated crossing time, track ID, class, time since the previous forward crossing). Each identity contributes at most one event to the selected line. The fixture uses an identity homography and synthetic coordinates; it is not a field accuracy benchmark.

## Process video

```sh
pip install ultralytics opencv-python
python -m traffic.detect road.mp4 --weights yolov9c.pt --device cpu --out detections.csv
python -m traffic.cli detections.csv --calibration road-homography.json --out outputs --line-x 10
```

Supply weights compatible with Ultralytics and a calibrated image-to-ground-plane 3×3 homography in JSON. The line is defined in the road coordinate system; align the x-axis with traffic direction. The adapter assumes constant frame rate and uses bounding-box bottom centers as ground contact estimates. Empty frames may be represented by a timestamp with an empty label.

## Original research

[`BTP_Bhavana.ipynb`](BTP_Bhavana.ipynb) preserves the original YOLOv9 experiments, custom auto-rickshaw detection, centroid tracking, speed, density and congestion analysis. Original video and custom weights are not distributed here. The new replay path isolates association, calibration and crossing calculations from detector dependencies.

## Measurement boundaries

A single planar homography assumes a locally planar road and fixed camera. Calibrate with surveyed correspondences and assess error on independent points before interpreting speeds. Constant-velocity association may switch identities during long occlusions or crowded scenes; it is not an appearance-based tracker. Crossing headway is aggregated across the selected line (not lane-specific). The video adapter has not been benchmarked against labeled footage; synthetic regression checks isolate algorithmic behavior. No live GPU performance claim is made for this pipeline.
