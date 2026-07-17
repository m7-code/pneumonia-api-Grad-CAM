---
title: PneumoFusion API
emoji: 🫁
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# PneumoFusion API

FastAPI service that predicts PNEUMONIA/NORMAL from a chest X-ray and returns
a Grad-CAM heatmap plus a circled infected-area image (both as base64 PNGs).

## 1.  model weights

Download `best_model.pth` from Google Drive and place it here:

```
models/best_model.pth
```

## 2. Local run (virtual environment)

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate
# Windows
venv\Scripts\activate

pip install -r requirements.txt

uvicorn app.main:app --reload
```

Server runs at: `http://127.0.0.1:8000`
Docs (Swagger UI): `http://127.0.0.1:8000/docs`

## 3. Docker run (Hugging Face Space)

This Space uses `requirements-hf.txt` and `Dockerfile` (CPU-only torch build).

## 4. API Endpoints

### `GET /health`
Checks service and model status.

### `POST /predict`
Send the image as form-data (`file` field).

Optional query param: `threshold` (default `0.65`) — controls Grad-CAM circle sensitivity.

**Example (curl):**
```bash
curl -X POST "https://<your-space-url>/predict?threshold=0.65" \
  -F "file=@chest_xray.png"
```

**Response:**
```json
{
  "prediction": "PNEUMONIA",
  "confidence": 99.9,
  "normal_prob": 0.1,
  "pneumonia_prob": 99.9,
  "heatmap_image_base64": "...",
  "circled_image_base64": "..."
}
```

The frontend can use `heatmap_image_base64` / `circled_image_base64` directly
as an `<img src="data:image/png;base64,<value>">`.

Confidence-based warnings (e.g. "low confidence, needs review") are handled
on the frontend side — the API only returns raw confidence values.