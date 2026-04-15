import time
from pathlib import Path

import cv2
from rich.console import Console
from ultralytics import YOLO

from .cameras import open_camera

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_WEIGHTS = MODELS_DIR / "yolov8n.pt"
CONF_THRESHOLD = 0.5


def list_available_models() -> list[Path]:
    if not MODELS_DIR.exists():
        return []
    return sorted(MODELS_DIR.glob("*.pt"))


def resolve_weights(name: str) -> Path:
    return MODELS_DIR / name

BOX_COLOR = (64, 255, 64)
TEXT_COLOR = (255, 255, 255)
TEXT_BG = (0, 0, 0)
FPS_COLOR = (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
CLOSE_KEYS = {ord("q"), 27}

console = Console()


def _load_model(weights: Path) -> YOLO:
    with console.status(f"[cyan]loading model {weights.name}…[/cyan]", spinner="dots"):
        model = YOLO(str(weights))
    return model


def _draw_label(frame, text: str, origin: tuple[int, int]) -> None:
    x, y = origin
    (tw, th), baseline = cv2.getTextSize(text, FONT, 0.5, 1)
    cv2.rectangle(frame, (x, y - th - baseline - 4), (x + tw + 6, y), TEXT_BG, -1)
    cv2.putText(frame, text, (x + 3, y - baseline - 2), FONT, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)


def _draw_detections(frame, result) -> None:
    boxes = result.boxes
    names = result.names
    if boxes is None or len(boxes) == 0:
        return
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, classes):
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
        _draw_label(frame, f"{names[cls_id]} {conf:.2f}", (x1, y1))


def _draw_fps(frame, fps: float) -> None:
    text = f"FPS {fps:5.1f}"
    _, width = frame.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, FONT, 0.7, 2)
    x = width - tw - 16
    y = 16 + th
    cv2.rectangle(frame, (x - 8, y - th - 6), (x + tw + 6, y + baseline + 2), TEXT_BG, -1)
    cv2.putText(frame, text, (x, y), FONT, 0.7, FPS_COLOR, 2, cv2.LINE_AA)


def _draw_hint(frame, text: str) -> None:
    height, _ = frame.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, FONT, 0.6, 2)
    x = 16
    y = height - 16
    cv2.rectangle(frame, (x - 6, y - th - 6), (x + tw + 6, y + baseline + 2), TEXT_BG, -1)
    cv2.putText(frame, text, (x, y), FONT, 0.6, (200, 200, 200), 2, cv2.LINE_AA)


def run_detection_loop(
    camera_index: int,
    conf: float = CONF_THRESHOLD,
    weights: Path = DEFAULT_WEIGHTS,
) -> None:
    model = _load_model(weights)
    cap = open_camera(camera_index)
    window = f"edge-vision-lab · detection · cam {camera_index}"
    fps = 0.0
    prev = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = model(frame, conf=conf, verbose=False)
            _draw_detections(frame, results[0])
            now = time.time()
            dt = now - prev
            prev = now
            if dt > 0:
                inst = 1.0 / dt
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            _draw_fps(frame, fps)
            _draw_hint(frame, "press Q or ESC to close")
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in CLOSE_KEYS:
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
