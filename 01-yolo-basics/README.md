# 01-yolo-basics

> *Real-time YOLOv8 detection and fine-tuning, wrapped in a single interactive CLI.*

Plug in a camera, pick a model, and see what it detects. Swap
the base weights for your own fine-tuned ones and watch the
predictions change on the fly. The whole thing lives behind
one command: `lab`.

## Features

- Camera discovery with persistent labels (Continuity Camera, USB, built-in).
- Live YOLOv8 detection with bounding boxes and FPS overlay.
- Model selector: base `yolov8n.pt` or any fine-tuned `.pt` in `models/`.
- Open-vocabulary detection via YOLO-World: add classes at runtime as plain text prompts, no retraining.
- Fine-tuning via Ultralytics on `datasets/<name>/{images,labels}/{train,val}`.
- Persistent settings in `~/.config/edge-vision-lab/`.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
lab
```
