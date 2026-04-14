# edge-vision-lab

Personal lab to learn computer vision and edge AI from scratch, with the long-term goal of building an intelligent home security system.

## Structure

The repo is organized as a **ladder of projects**. Each step lives in its own subfolder under `steps/`, with its own README and its own code. Every step teaches a concrete piece of the stack and unlocks the next one.

```
steps/
├── 01-hello-yolo/       # Live detection on the webcam with YOLOv8
├── 02-ip-camera/        # Capture from IP camera + event persistence
├── 03-edge-jetson/      # Same pipeline running on a Jetson Orin Nano
├── 04-retraining/       # Fine-tuning with custom images
└── 05-minimal-system/   # Alerts + storage + dashboard
```

## Starting hardware

- MacBook Air M3, 8 GB RAM, macOS 26
- Built-in FaceTime HD webcam
- iPhone as an additional camera (Continuity Camera)

Extra hardware is added only when a step needs it (external SSD, IP cameras, Jetson).

## Philosophy

- Every step is a self-contained project that can be shown off on its own.
- YAGNI: nothing is built until the current step actually needs it.
- Heavy storage and training are pushed to external services (USB-C SSD, Google Colab) when the Mac can't keep up.
