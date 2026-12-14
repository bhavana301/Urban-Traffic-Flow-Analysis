"""Optional video-to-detection CSV adapter for Ultralytics models."""
import argparse
import csv
import math


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--confidence", type=float, default=0.25)
    args = p.parse_args()
    import cv2
    from ultralytics import YOLO
    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("video must have a valid frame rate")
        with open(args.out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "label", "x_px", "y_px"])
            frame_index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = model.predict(frame, device=args.device, conf=args.confidence, verbose=False)[0]
                boxes = result.boxes
                n = 0
                if boxes is not None:
                    for box, cls in zip(boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist()):
                        x1, y1, x2, y2 = box
                        label = result.names[int(cls)]
                        if label not in {"car", "truck", "bus", "motorcycle", "bicycle", "auto-rickshaw", "autorickshaw", "rickshaw"}:
                            continue
                        writer.writerow([frame_index / fps, label, (x1 + x2) / 2, y2])
                        n += 1
                if not n:
                    writer.writerow([frame_index / fps, "", "", ""])
                frame_index += 1
    finally:
        cap.release()


if __name__ == "__main__":
    main()
