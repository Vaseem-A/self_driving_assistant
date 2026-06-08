# src/detection/yolo_realtime.py
import argparse
import os
import sys

import cv2
from ultralytics import YOLO

# Ensure src is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)


def run_webcam(model_path, cam_index=0):
    print(f"Using model: {model_path}")
    model = YOLO(model_path)  # COCO or custom model

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {cam_index}")

    print("Press 'q' to quit.")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        frame_idx += 1

        # Optional: resize for speed on laptop
        # frame = cv2.resize(frame, (640, 480))

        results = model.predict(
            frame,
            conf=0.25,
            iou=0.45,
            verbose=False,
        )

        res = results[0]
        annotated = res.plot()

        h, w, _ = annotated.shape

        # ---------- Assistant driver logic ----------
        warning_texts = []

        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()   # [N, 4]
            classes = res.boxes.cls.cpu().numpy()  # [N]

            for box, cls_id in zip(boxes, classes):
                x1, y1, x2, y2 = box
                box_w = x2 - x1
                box_h = y2 - y1
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                box_area = box_w * box_h
                frame_area = w * h
                area_ratio = box_area / (frame_area + 1e-6)

                # COCO IDs for YOLO11n: 0=person, 2=car, 3=motorcycle, 5=bus, 7=truck
                if cls_id == 0:  # person
                    if cy > 0.6 * h and 0.3 * w < cx < 0.7 * w and area_ratio > 0.02:
                        warning_texts.append("Pedestrian ahead!")
                elif cls_id in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
                    if cy > 0.5 * h and 0.35 * w < cx < 0.65 * w and area_ratio > 0.04:
                        warning_texts.append("Vehicle too close ahead!")

        warning_texts = list(dict.fromkeys(warning_texts))

        y_offset = 40
        for text in warning_texts:
            cv2.putText(
                annotated,
                text,
                (30, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            y_offset += 40
        # ---------- End assistant driver logic ----------

        cv2.imshow("Assistant Driver - Webcam", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Quit requested.")
            break

        if frame_idx % 30 == 0:
            print(f"Processed frame {frame_idx}")

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="../src/yolo11n.pt",  # or your custom traffic_signs model
        help="Path to YOLO .pt weights",
    )
    parser.add_argument(
        "--cam",
        type=int,
        default=0,
        help="Camera index (0 = default laptop cam)",
    )
    args = parser.parse_args()

    run_webcam(model_path=args.model, cam_index=args.cam)


if __name__ == "__main__":
    main()