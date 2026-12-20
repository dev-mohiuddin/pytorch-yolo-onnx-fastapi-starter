"""Measure ONNX Runtime latency and FPS on THIS machine. Prints measured values only.

Usage:
    python benchmark.py --model best.onnx --images samples/
    python benchmark.py --model best.onnx --images samples/ --runs 100 --threads 4
"""
from __future__ import annotations

import argparse
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from yolo_onnx import postprocess, preprocess

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_images(folder: Path) -> list[np.ndarray]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS) if folder.is_dir() else [folder]
    imgs = [im for im in (cv2.imread(str(p)) for p in paths) if im is not None]
    if not imgs:
        raise SystemExit("No readable images found in " + str(folder))
    return imgs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", default="samples/")
    ap.add_argument("--imgsz", type=int, default=None, help="default: read from the model input shape")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=None, help="intra-op threads (default: ONNX Runtime default)")
    args = ap.parse_args()

    opts = ort.SessionOptions()
    if args.threads:
        opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(args.model, sess_options=opts, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    imgsz = args.imgsz or (inp.shape[2] if isinstance(inp.shape[2], int) else 640)

    images = load_images(Path(args.images))
    prepared = [preprocess(im, imgsz) for im in images]

    def run_once(i: int) -> tuple[float, float]:
        x, scale, pad = prepared[i % len(prepared)]
        t0 = time.perf_counter()
        out = session.run(None, {inp.name: x})
        t1 = time.perf_counter()
        postprocess(out[0], scale, pad, images[i % len(images)].shape[:2])
        t2 = time.perf_counter()
        return (t1 - t0) * 1000, (t2 - t1) * 1000

    for i in range(args.warmup):
        run_once(i)
    infer, post = [], []
    for i in range(args.runs):
        a, b = run_once(i)
        infer.append(a)
        post.append(b)

    total = [a + b for a, b in zip(infer, post)]
    mean_total = statistics.mean(total)
    print("Device:", platform.processor() or platform.machine(), "|", platform.system(), platform.release())
    print("Providers:", session.get_providers())
    print("Model:", args.model, "| imgsz:", imgsz, "| images:", len(images), "| runs:", args.runs)
    print(f"Inference  mean {statistics.mean(infer):.2f} ms | median {statistics.median(infer):.2f} ms | p95 {np.percentile(infer, 95):.2f} ms")
    print(f"Postproc   mean {statistics.mean(post):.2f} ms")
    print(f"End-to-end mean {mean_total:.2f} ms | FPS {1000.0 / mean_total:.1f} (batch size 1, preprocessing excluded)")


if __name__ == "__main__":
    main()
