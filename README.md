# Self Driving Assistant

This project is a basic self-driving assistant system built using Python, OpenCV, and YOLO object detection.

## Features
- Detects road objects in video or webcam feed.
- Identifies people, cars, buses, motorcycles, and trucks.
- Shows warnings such as:
  - Pedestrian ahead!
  - Vehicle too close ahead!
- Saves an annotated output video.

## Project Structure
- `src/detection/full_demo.py` — runs detection on video files.
- `src/detection/yolo_realtime.py` — runs detection on webcam.
- `src/yolo11n.pt` — YOLO model weights.
- `data/raw/` — input videos.
- `outputs/` — processed output videos.

## How It Works
1. Load a road video or webcam.
2. Run YOLO detection on each frame.
3. Check object position and size.
4. Display warning messages if a road user appears close or risky.
5. Save the output video with bounding boxes and alerts.

## Requirements
Install the required Python packages from `requirements.txt`.

## Example Run
```bash
python detection/full_demo.py --video ../data/raw/road1.mp4 --output ../outputs/assistant_road1.mp4 --show
```

## Notes
This is an assistant system, not a full autonomous driving system. It helps detect road hazards and provides visual warnings to support safer driving.