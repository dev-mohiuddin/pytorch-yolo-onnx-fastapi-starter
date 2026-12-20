"""Shared pre/post-processing for YOLO detection models exported to ONNX by Ultralytics.

Expected ONNX output: shape (1, 4 + num_classes, num_anchors) with [cx, cy, w, h, class scores...].
Preprocessing uses letterboxing (resize keeping aspect ratio + padding), like Ultralytics.
"""
from __future__ import annotations

import ast

import cv2
import numpy as np

Box = dict  # {"box": [x1, y1, x2, y2], "score": float, "class_id": int, "label": str}


def letterbox(img: np.ndarray, size: int = 640, color: tuple[int, int, int] = (114, 114, 114)):
    """Resize with unchanged aspect ratio and pad to (size, size). Returns image, scale, (pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, (left, top)


def preprocess(img_bgr: np.ndarray, size: int = 640):
    padded, scale, pad = letterbox(img_bgr, size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]
    return np.ascontiguousarray(x), scale, pad


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    """Plain NumPy non-maximum suppression. boxes: (N, 4) xyxy."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


def postprocess(
    output: np.ndarray,
    scale: float,
    pad: tuple[int, int],
    orig_shape: tuple[int, int],
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    class_names: dict[int, str] | None = None,
    max_det: int = 300,
) -> list[Box]:
    """Decode raw YOLO ONNX output into boxes in original-image pixel coordinates."""
    pred = np.squeeze(output, axis=0) if output.ndim == 3 else output
    # Ultralytics exports channels-first output (4 + num_classes, num_anchors); channels < anchors
    # in practice, but handle a single-anchor edge case explicitly.
    if pred.shape[0] < pred.shape[1] or (pred.shape[1] < 5 <= pred.shape[0]):
        pred = pred.T  # -> (num_anchors, 4 + num_classes)
    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)
    mask = scores >= conf_thres
    boxes_xywh, scores, class_ids = boxes_xywh[mask], scores[mask], class_ids[mask]
    if len(boxes_xywh) == 0:
        return []

    cx, cy, w, h = boxes_xywh.T
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    # class-aware NMS: offset boxes by class so different classes never suppress each other
    offset = class_ids[:, None].astype(np.float32) * 7680.0
    keep = nms(xyxy + offset, scores, iou_thres)[:max_det]

    pad_x, pad_y = pad
    oh, ow = orig_shape
    results: list[Box] = []
    for i in keep:
        x1, y1, x2, y2 = xyxy[i]
        x1 = float(np.clip((x1 - pad_x) / scale, 0, ow))
        x2 = float(np.clip((x2 - pad_x) / scale, 0, ow))
        y1 = float(np.clip((y1 - pad_y) / scale, 0, oh))
        y2 = float(np.clip((y2 - pad_y) / scale, 0, oh))
        cid = int(class_ids[i])
        results.append(
            {
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "score": round(float(scores[i]), 4),
                "class_id": cid,
                "label": (class_names or {}).get(cid, str(cid)),
            }
        )
    return results


def names_from_metadata(session) -> dict[int, str]:
    """Read class names stored in the ONNX metadata by the Ultralytics exporter."""
    meta = session.get_modelmeta().custom_metadata_map or {}
    raw = meta.get("names")
    if not raw:
        return {}
    try:
        parsed = ast.literal_eval(raw)
        return {int(k): str(v) for k, v in parsed.items()}
    except (ValueError, SyntaxError, AttributeError):
        return {}


def draw(img_bgr: np.ndarray, detections: list[Box]) -> np.ndarray:
    out = img_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(out, d["label"] + " " + format(d["score"], ".2f"), (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
    return out
