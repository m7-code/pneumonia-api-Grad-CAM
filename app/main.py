import base64
import io

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from app.model import load_model, predict_image

app = FastAPI(
    title="PneumoFusion API",
    description="Chest X-Ray pneumonia detection + Grad-CAM localization",
    version="1.0.0",
)

# Production mein "*" ki jaga apni frontend domain daalna (e.g. https://yourapp.com)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


@app.on_event("startup")
def startup_event():
    global model
    model = load_model()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


def _encode_image(img_array) -> str:
    success, buffer = cv2.imencode(".png", cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    if not success:
        raise HTTPException(status_code=500, detail="Image encoding failed")
    return base64.b64encode(buffer).decode("utf-8")


@app.post("/predict")
async def predict(file: UploadFile = File(...), threshold: float = 0.65):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    result = predict_image(model, image, threshold=threshold)

    return {
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "normal_prob": result["normal_prob"],
        "pneumonia_prob": result["pneumonia_prob"],
        "heatmap_image_base64": _encode_image(result["heatmap"]),
        "circled_image_base64": _encode_image(result["circled"]),
    }
