import contextlib
import json
import os
import time
from pathlib import Path

import cv2

MAX_CAMERA_PROBE = 5
CONFIG_DIR = Path(os.path.expanduser("~/.config/edge-vision-lab"))
CAMERA_MAPPING_FILE = CONFIG_DIR / "cameras.json"


@contextlib.contextmanager
def _quiet_stderr():
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def _probe_camera(index: int) -> tuple[bool, int, int]:
    with _quiet_stderr():
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            return False, 0, 0
        ok, frame = cap.read()
        cap.release()
    if not ok:
        return False, 0, 0
    height, width = frame.shape[:2]
    return True, width, height


def load_mapping() -> dict[int, str]:
    if not CAMERA_MAPPING_FILE.exists():
        return {}
    try:
        data = json.loads(CAMERA_MAPPING_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    result = {}
    for key, value in data.items():
        try:
            result[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return result


def save_mapping(mapping: dict[int, str]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CAMERA_MAPPING_FILE.write_text(
        json.dumps({str(k): v for k, v in mapping.items()}, indent=2) + "\n"
    )


def list_cameras(max_index: int = MAX_CAMERA_PROBE) -> list[tuple[int, int, int, str]]:
    mapping = load_mapping()
    found = []
    for index in range(max_index):
        ok, width, height = _probe_camera(index)
        if not ok:
            continue
        name = mapping.get(index) or f"camera {index}"
        found.append((index, width, height, name))
    return found


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise RuntimeError(f"could not open camera at index {index}")
    return cap


def preview_camera(index: int, seconds: float = 3.0) -> None:
    cap = open_camera(index)
    window = f"edge-vision-lab · identify · camera {index}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    label = f"CAMERA {index}"
    close_keys = {ord("q"), 27}
    started = time.time()
    try:
        while time.time() - started < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            (tw, th), _ = cv2.getTextSize(label, font, 3.0, 6)
            h, w = frame.shape[:2]
            x = (w - tw) // 2
            y = (h + th) // 2
            cv2.rectangle(
                frame, (x - 20, y - th - 20), (x + tw + 20, y + 20), (0, 0, 0), -1
            )
            cv2.putText(
                frame, label, (x, y), font, 3.0, (0, 255, 255), 6, cv2.LINE_AA
            )
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in close_keys:
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyWindow(window)
        cv2.waitKey(1)
