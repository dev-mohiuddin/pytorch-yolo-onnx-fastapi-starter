"""FastAPI inference endpoint using ONNX Runtime, returning decoded detections.

Run:
    MODEL_PATH=best.onnx uvicorn app:app --port 8000

Test:
    curl -F "file=@samples/bus.jpg" http://localhost:8000/predict
"""
from __future__ import annotations

import io
import os

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from yolo_onnx import draw, names_from_metadata, postprocess, preprocess

MODEL = os.getenv("MODEL_PATH", "best.onnx")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

session: ort.InferenceSession | None = None
class_names: dict[int, str] = {}
imgsz = int(os.getenv("IMGSZ", "640"))

app = FastAPI(title="YOLO ONNX inference", version="1.0.0")


def get_session() -> ort.InferenceSession:
    """Load the model lazily so the app can start and report a clear error if it is missing."""
    global session, class_names, imgsz
    if session is None:
        if not os.path.exists(MODEL):
            raise HTTPException(status_code=503, detail="Model file not found: " + MODEL + ". Export one with export_onnx.py.")
        session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
        class_names = names_from_metadata(session)
        shape = session.get_inputs()[0].shape
        if "IMGSZ" not in os.environ and len(shape) == 4 and isinstance(shape[2], int):
            imgsz = shape[2]
    return session


def decode_image(data: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def detect(img_bgr: np.ndarray, conf: float, iou: float) -> list[dict]:
    s = get_session()
    x, scale, pad = preprocess(img_bgr, imgsz)
    out = s.run(None, {s.get_inputs()[0].name: x})
    return postprocess(out[0], scale, pad, img_bgr.shape[:2], conf_thres=conf, iou_thres=iou, class_names=class_names)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": session is not None, "model_path": MODEL}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
) -> dict:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large")
    img = decode_image(data)
    detections = detect(img, conf, iou)
    h, w = img.shape[:2]
    return {"image_size": {"width": w, "height": h}, "count": len(detections), "detections": detections}


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.0, le=1.0)):
    """Same as /predict but returns the image with boxes drawn (JPEG)."""
    from fastapi.responses import Response

    img = decode_image(await file.read())
    detections = detect(img, conf, 0.45)
    ok, buf = cv2.imencode(".jpg", draw(img, detections))
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode image")
    return Response(content=buf.tobytes(), media_type="image/jpeg")
