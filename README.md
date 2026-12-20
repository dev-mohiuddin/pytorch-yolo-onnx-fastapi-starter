# PyTorch YOLO → ONNX → FastAPI Starter

Train or fine-tune a YOLO (You Only Look Once) object detection model in PyTorch, export it to ONNX (Open Neural Network Exchange), verify the exported model against PyTorch, benchmark it on your own hardware, and serve it with FastAPI + ONNX Runtime.

## Pipeline

```
Dataset (YOLO format) → train → evaluate on held-out split → export ONNX → verify → benchmark → serve (FastAPI)
```

## What's inside

| Path | Purpose |
|---|---|
| [`train.py`](train.py) | Train / fine-tune with Ultralytics using [`configs/train.yaml`](configs/train.yaml) or CLI flags, then evaluate |
| [`export_onnx.py`](export_onnx.py) | Export to ONNX, run the ONNX checker, print input/output shapes, optionally compare PyTorch vs ONNX detections on an image |
| [`benchmark.py`](benchmark.py) | Measure latency (mean / median / p95) and FPS on the machine where you run it |
| [`app.py`](app.py) | FastAPI service: `POST /predict` returns decoded boxes, scores and labels; `POST /predict/image` returns the image with boxes drawn |
| [`yolo_onnx.py`](yolo_onnx.py) | Letterbox preprocessing, output decoding, class-aware non-maximum suppression (NMS), drawing |
| [`tests/test_postprocess.py`](tests/test_postprocess.py) | Offline unit tests for preprocessing, NMS and coordinate mapping |
| `samples/` | Put a few public sample images here |

## Quick start

```bash
git clone https://github.com/dev-mohiuddin/pytorch-yolo-onnx-fastapi-starter
cd pytorch-yolo-onnx-fastapi-starter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Train (coco8.yaml is a tiny public sample dataset downloaded automatically)
python train.py --data coco8.yaml --model yolo11n.pt --epochs 50
# or use your own dataset:  python train.py --data path/to/data.yaml --model yolo11n.pt --epochs 50

# 2. Export to ONNX and verify
python export_onnx.py --weights runs/detect/train/weights/best.pt --output best.onnx
python export_onnx.py --weights yolo11n.pt --image samples/your_image.jpg   # compare detections

# 3. Benchmark on your target hardware
python benchmark.py --model best.onnx --images samples/

# 4. Serve
MODEL_PATH=best.onnx uvicorn app:app --port 8000
curl -F "file=@samples/your_image.jpg" "http://localhost:8000/predict?conf=0.25"
```

Example `/predict` response:

```json
{
  "image_size": {"width": 1280, "height": 720},
  "count": 1,
  "detections": [
    {"box": [143.1, 200.8, 1134.8, 712.4], "score": 0.79, "class_id": 0, "label": "person"}
  ]
}
```

Boxes are `[x1, y1, x2, y2]` in pixels of the uploaded image.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Good practices built in

- Keep the test split separate from training and validation (`train.py` evaluates on `test` when the dataset defines it)
- Split by source/scene/session when images are related, to avoid leakage
- Compare ONNX outputs with PyTorch outputs after export (`export_onnx.py --image ...`)
- Letterbox preprocessing matches the exported model's expected input, so boxes map back correctly to the original image
- Measure latency on the actual target device (CPU, GPU, Jetson); `benchmark.py` prints only measured values

## Notes

- Works with Ultralytics detection models exported **without** `nms=True` (raw output shape `(1, 4 + classes, anchors)`).
- Model weights (`*.pt`, `*.onnx`) are git-ignored; share them through releases or storage instead.
- Ultralytics is licensed under AGPL-3.0; check its license terms if you distribute a product built on it. The code in this repository is MIT-licensed.

## License

[MIT](LICENSE)

---

Need a custom computer vision model trained and deployed? You can order through my Fiverr gig:
[PyTorch deep learning and computer vision models](https://www.fiverr.com/mern_mohiuddin/train-custom-deep-learning-and-computer-vision-ai-models-in-pytorch) · [Fiverr profile](https://www.fiverr.com/mern_mohiuddin)
