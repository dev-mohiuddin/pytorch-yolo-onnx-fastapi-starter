"""Train or fine-tune a YOLO detection model with Ultralytics.

Usage:
    python train.py --data path/to/data.yaml --model yolo11n.pt --epochs 50
    python train.py --config configs/train.yaml
    python train.py --data coco8.yaml --epochs 1 --device cpu     # quick smoke test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load_config(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML config (see configs/train.yaml)")
    ap.add_argument("--data", default=None, help="dataset YAML in YOLO format")
    ap.add_argument("--model", default=None, help="pretrained weights, e.g. yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default=None, help='e.g. "cpu", "0"')
    ap.add_argument("--project", default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    cfg = {
        "model": "yolo11n.pt",
        "data": "coco8.yaml",
        "epochs": 50,
        "imgsz": 640,
        "batch": 16,
        "patience": 20,
        "device": None,
        "project": "runs/detect",
        "name": "train",
        "seed": 0,
    }
    cfg.update(load_config(args.config))
    for key in ("data", "model", "epochs", "imgsz", "batch", "device", "project", "name"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    from ultralytics import YOLO

    model = YOLO(cfg["model"])
    results = model.train(
        data=cfg["data"],
        epochs=int(cfg["epochs"]),
        imgsz=int(cfg["imgsz"]),
        batch=int(cfg["batch"]),
        patience=int(cfg["patience"]),
        device=cfg["device"],
        project=cfg["project"],
        name=cfg["name"],
        seed=int(cfg["seed"]),
    )
    save_dir = Path(results.save_dir)
    print("Best weights:", save_dir / "weights" / "best.pt")

    # Evaluate on the held-out test split if the dataset defines one; otherwise on validation.
    print("Evaluating best checkpoint...")
    metrics = model.val(data=cfg["data"], split="test" if _has_test_split(cfg["data"]) else "val")
    print(f"mAP50-95: {metrics.box.map:.4f}  mAP50: {metrics.box.map50:.4f}")


def _has_test_split(data: str) -> bool:
    p = Path(data)
    if not p.exists():
        return False
    try:
        with open(p, "r", encoding="utf-8") as f:
            return bool((yaml.safe_load(f) or {}).get("test"))
    except Exception:
        return False


if __name__ == "__main__":
    main()
