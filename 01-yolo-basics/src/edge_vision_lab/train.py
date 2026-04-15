import time
from pathlib import Path

from rich.console import Console
from rich.rule import Rule
from rich.text import Text
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "datasets" / "baby-monitor"
DATA_YAML = DATASET_ROOT / "data.yaml"
BASE_MODEL = PROJECT_ROOT / "models" / "yolov8n-seg.pt"

TRAIN_CONFIG = {
    "epochs": 50,
    "imgsz": 640,
    "batch": 8,
    "device": "mps",
    "workers": 4,
    "patience": 20,
    "project": str(PROJECT_ROOT / "runs"),
    "name": "baby-monitor-v1",
    "exist_ok": False,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
console = Console()


def count_images(split: str) -> int:
    images_dir = DATASET_ROOT / split / "images"
    if not images_dir.exists():
        return 0
    return sum(1 for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def print_banner() -> None:
    n_train = count_images("train")
    n_val = count_images("valid")

    console.print()
    console.print(Text("EDGE VISION LAB", style="bold cyan"))
    console.print(Text("═══════════════", style="cyan"))
    console.print()
    header = Text()
    header.append("  ▸ TRAINING  ", style="bold")
    header.append("segmentation", style="magenta")
    console.print(header)
    console.print()

    rows = [
        ("base model", BASE_MODEL.name),
        ("dataset", f"baby-monitor  ({n_train} train / {n_val} val)"),
        ("classes", "1 → baby-monitor"),
        None,
        ("epochs", str(TRAIN_CONFIG["epochs"])),
        ("batch", str(TRAIN_CONFIG["batch"])),
        ("imgsz", str(TRAIN_CONFIG["imgsz"])),
        ("device", f"{TRAIN_CONFIG['device']}   (Apple GPU)"),
        ("patience", str(TRAIN_CONFIG["patience"])),
        ("workers", str(TRAIN_CONFIG["workers"])),
        None,
        ("output", f"runs/segment/{TRAIN_CONFIG['name']}"),
    ]

    for row in rows:
        if row is None:
            console.print()
            continue
        key, value = row
        line = Text()
        line.append(f"    {key:<12}", style="dim")
        line.append("·  ", style="cyan")
        line.append(value, style="white")
        console.print(line)

    console.print()
    console.print(Rule(style="dim"))
    console.print()

    for i in (3, 2, 1):
        console.print(f"  starting in {i}...", style="dim", end="\r")
        time.sleep(0.6)
    console.print("  starting now...     ", style="bold green")
    console.print()


def main() -> None:
    print_banner()
    model = YOLO(str(BASE_MODEL))
    model.train(data=str(DATA_YAML), **TRAIN_CONFIG)


if __name__ == "__main__":
    main()
