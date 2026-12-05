# Urban Traffic Flow Analysis

Turning ordinary road video into traffic metrics: vehicle detection, tracking, speed, density, congestion and headway, built for mixed Indian traffic that includes auto-rickshaws.

B.Tech project, IIT Guwahati.

## What it does

1. **Detects vehicles** in every frame with **YOLOv9** (cars, buses, trucks, motorcycles, bicycles, pedestrians), plus a **custom-trained YOLOv9 model for auto-rickshaws**, a class that standard COCO models miss.
2. **Tracks each vehicle** across frames with a centroid tracker that assigns persistent IDs.
3. **Maps pixels to real-world coordinates** using a fixed coordinate system and road-scale calibration (0.04 m per pixel).
4. **Exports trajectories** (vehicle ID, class, position, time) to CSV, plus an annotated output video.
5. **Computes traffic metrics** from the trajectories:
   - Speed per vehicle and vehicle paths
   - Vehicle count over time (a density proxy) and region-wise distribution
   - Congestion index over rolling time windows
   - Headway between consecutive vehicles

## Performance

YOLOv9 inference runs at about **20 ms per frame** (384×640) on a GPU.

## Stack

Python · Ultralytics YOLOv9 · OpenCV · pandas · NumPy · Matplotlib

## Run it

The notebook `BTP_Bhavana.ipynb` was run on Kaggle with a GPU.

1. Install dependencies: `pip install ultralytics opencv-python pandas matplotlib`
2. Set the video path and the path to the auto-rickshaw model weights.
3. Run the cells in order: detection and tracking first, then the metric cells (speed, density, congestion, headway).

## Note

Input videos and the custom auto-rickshaw weights are not included in this repo.
