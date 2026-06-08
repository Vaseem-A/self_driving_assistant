# src/detection/full_demo.py
import argparse
from pathlib import Path
import os
import sys

import cv2
from ultralytics import YOLO

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(CURRENT_DIR)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)


def run_demo(video_path, output_path, model_path, show=True):
    video_path = Path(video_path)
    output_path = Path(output_path)
    model_path = Path(model_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"Input video: {video_path}")
    print(f"Output video: {output_path}")
    print(f"Model: {model_path}")

    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    in_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    print(f"Video opened: {in_width}x{in_height} @ {fps} FPS")

    # Smaller output for speed
    out_w, out_h = 960, 540

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")
    print(f"Writer created: {out_w}x{out_h} @ {fps} FPS")

    frame_idx = 0

    # Warning sensitivity
    person_area_thresh = 0.02
    vehicle_area_thresh = 0.04

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or read error.")
            break

        frame_idx += 1

        # Resize input further for CPU speed
        frame_resized = cv2.resize(frame, (out_w, out_h))

        # Fast YOLO inference on CPU: smaller imgsz and half=False [web:204]
        results = model.predict(
            frame_resized,
            conf=0.3,
            iou=0.45,
            imgsz=480,
            device="cpu",
            verbose=False,
        )

        res = results[0]
        annotated = res.plot()

        if annotated.shape[1] != out_w or annotated.shape[0] != out_h:
            annotated = cv2.resize(annotated, (out_w, out_h))

        h, w, _ = annotated.shape

        warning_texts = []

        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            classes = res.boxes.cls.cpu().numpy()

            for box, cls_id in zip(boxes, classes):
                x1, y1, x2, y2 = box
                box_w = x2 - x1
                box_h = y2 - y1
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                box_area = box_w * box_h
                frame_area = w * h
                area_ratio = box_area / (frame_area + 1e-6)

                # COCO IDs: 0=person, 2=car, 3=motorcycle, 5=bus, 7=truck
                if cls_id == 0:
                    if cy > 0.6 * h and 0.3 * w < cx < 0.7 * w and area_ratio > person_area_thresh:
                        warning_texts.append("Pedestrian ahead!")
                elif cls_id in [2, 3, 5, 7]:
                    if cy > 0.5 * h and 0.35 * w < cx < 0.65 * w and area_ratio > vehicle_area_thresh:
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

        writer.write(annotated)

        if show:
            cv2.imshow("Assistant Driver - Video", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Quit requested.")
                break

        if frame_idx % 10 == 0:
            print(f"Processed frame {frame_idx}")

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    print("Done. Total frames:", frame_idx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=str,
        default="../data/raw/road1.mp4",
        help="Path to input video",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="../outputs/assistant_road1.mp4",
        help="Path to output video",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="../src/yolo11n.pt",
        help="Path to YOLO .pt weights",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show video window",
    )
    args = parser.parse_args()

    run_demo(
        video_path=args.video,
        output_path=args.output,
        model_path=args.model,
        show=args.show,
    )


if __name__ == "__main__":
    main()