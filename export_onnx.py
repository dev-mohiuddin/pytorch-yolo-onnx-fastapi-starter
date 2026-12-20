"""Export a YOLO .pt model to ONNX and verify the exported model.

Usage:
    python export_onnx.py --weights runs/detect/train/weights/best.pt
    python export_onnx.py --weights yolo11n.pt --imgsz 640
    python export_onnx.py --weights yolo11n.pt --image samples/bus.jpg   # also compare detections
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="export FP16 (GPU inference)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--output", default=None, help="copy the exported .onnx to this path")
    ap.add_argument("--image", default=None, help="optional image to compare PyTorch vs ONNX detections")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, half=args.half, dynamic=False,
                                 simplify=True, opset=args.opset))
    if args.output:
        shutil.copy2(exported, args.output)
        exported = Path(args.output)
    print("Exported:", exported)

    if args.no_verify:
        return

    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(str(exported)))
    print("ONNX checker: OK")

    session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    x = np.random.rand(1, 3, args.imgsz, args.imgsz).astype(dtype)
    out = session.run(None, {inp.name: x})
    print("Input:", inp.name, inp.shape, inp.type)
    print("Output shapes:", [list(o.shape) for o in out])

    if args.image:
        compare_detections(model, exported, Path(args.image), args.imgsz)


def compare_detections(pt_model, onnx_path: Path, image: Path, imgsz: int) -> None:
    import cv2

    from yolo_onnx import names_from_metadata, postprocess, preprocess
    import onnxruntime as ort

    img = cv2.imread(str(image))
    if img is None:
        raise SystemExit("Could not read image: " + str(image))
        # rect=False pads to a square, the same letterbox preprocessing used for the ONNX model
    pt = pt_model.predict(img, imgsz=imgsz, conf=0.25, verbose=False, rect=False)[0]
    pt_boxes = sorted([(pt.names[int(c)], float(s), b) for c, s, b in zip(pt.boxes.cls, pt.boxes.conf, pt.boxes.xyxy.tolist())],
                      key=lambda t: -t[1])

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x, scale, pad = preprocess(img, imgsz)
    raw = session.run(None, {session.get_inputs()[0].name: x})[0]
    dets = postprocess(raw, scale, pad, img.shape[:2], class_names=names_from_metadata(session))
    ox_boxes = sorted([(d["label"], d["score"], d["box"]) for d in dets], key=lambda t: -t[1])

    print(f"PyTorch detections: {len(pt_boxes)}  ONNX detections: {len(ox_boxes)}")
    for a, b in zip(pt_boxes, ox_boxes):
        ab = [round(v, 1) for v in a[2]]
        print(f"  {a[0]:<12} {a[1]:.3f} {str(ab):<32} |   {b[0]:<12} {b[1]:.3f} {b[2]}")
    if len(pt_boxes) != len(ox_boxes):
        print("Note: counts differ slightly near the confidence threshold; compare boxes visually if needed.")


if __name__ == "__main__":
    main()
