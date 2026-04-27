import base64
import io
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import easyocr
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "anpr_best.pt"

app = FastAPI(
    title="ANPR Demo API",
    version="1.0.0",
    description="Local number plate detection + OCR demo powered by YOLOv8 and EasyOCR.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/assets", StaticFiles(directory=str(BASE_DIR)), name="assets")


@lru_cache(maxsize=1)
def get_detector() -> YOLO:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


@lru_cache(maxsize=1)
def get_reader() -> easyocr.Reader:
    return easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)


def encode_image(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise ValueError("Could not encode image")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def clean_plate_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9-]", "", text.upper())


def preprocess_variants(crop: np.ndarray) -> list[tuple[str, np.ndarray]]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(upscaled)
    bilateral = cv2.bilateralFilter(upscaled, 7, 45, 45)
    _, otsu = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return [
        ("grayscale", upscaled),
        ("clahe", clahe),
        ("otsu", otsu),
    ]


def extract_ocr_candidates(crop: np.ndarray) -> list[dict[str, Any]]:
    reader = get_reader()
    candidates: list[dict[str, Any]] = []

    for variant_name, image in preprocess_variants(crop):
        ocr = reader.readtext(
            image,
            detail=1,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
        )
        tokens = [item[1] for item in ocr if item[2] > 0.2]
        cleaned = clean_plate_text("".join(tokens))
        if not cleaned:
            continue
        avg_conf = float(sum(item[2] for item in ocr) / max(len(ocr), 1))
        candidates.append(
            {
                "variant": variant_name,
                "text": cleaned,
                "ocr_confidence": round(avg_conf, 3),
            }
        )

    candidates.sort(
        key=lambda item: (item["ocr_confidence"], len(item["text"])),
        reverse=True,
    )
    return candidates


def annotate_detection(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    plate_text: str,
    det_conf: float,
) -> np.ndarray:
    annotated = image.copy()
    x1, y1, x2, y2 = bbox
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (33, 202, 151), 3)
    label = f"{plate_text} ({det_conf:.2f})"
    cv2.rectangle(
        annotated,
        (x1, max(0, y1 - 34)),
        (min(annotated.shape[1], x1 + 260), y1),
        (5, 33, 41),
        -1,
    )
    cv2.putText(
        annotated,
        label,
        (x1 + 8, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (237, 255, 248),
        2,
        cv2.LINE_AA,
    )
    return annotated


def choose_box(result: Any) -> tuple[tuple[int, int, int, int] | None, float]:
    if result.boxes is None or len(result.boxes) == 0:
        return None, 0.0

    best_index = int(result.boxes.conf.argmax().item())
    best_box = result.boxes[best_index]
    x1, y1, x2, y2 = map(int, best_box.xyxy[0].tolist())
    return (x1, y1, x2, y2), float(best_box.conf[0].item())


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.cuda.is_available(),
        "model_loaded": MODEL_PATH.exists(),
    }


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    return {
        "title": "CV + CNN + Transformer-based Number Plate Recognition",
        "model": MODEL_PATH.name if MODEL_PATH.exists() else None,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "assets": [
            name
            for name in ["inference_results.jpg", "training_curves.jpg", "ocr_ds3_results.jpg"]
            if (BASE_DIR / name).exists()
        ],
    }


@app.post("/api/infer")
async def infer(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
        image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode the uploaded image: {e}")

    detector = get_detector()
    result = detector.predict(image, imgsz=640, conf=0.25, verbose=False)[0]
    bbox, det_conf = choose_box(result)

    if bbox is None:
        return {
            "success": True,
            "detected": False,
            "plate_text": "No plate detected",
            "detection_confidence": 0.0,
            "ocr_candidates": [],
            "annotated_image": encode_image(image),
            "crop_image": None,
            "image_width": image.shape[1],
            "image_height": image.shape[0],
        }

    pad = 8
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    crop = image[y1:y2, x1:x2]
    candidates = extract_ocr_candidates(crop)
    best_text = candidates[0]["text"] if candidates else "UNCLEAR"
    ocr_conf = candidates[0]["ocr_confidence"] if candidates else 0.0
    annotated = annotate_detection(image, (x1, y1, x2, y2), best_text, det_conf)

    return {
        "success": True,
        "detected": True,
        "plate_text": best_text,
        "detection_confidence": round(det_conf, 3),
        "ocr_confidence": round(ocr_conf, 3),
        "ocr_candidates": candidates[:3],
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "annotated_image": encode_image(annotated),
        "crop_image": encode_image(crop),
        "image_width": w,
        "image_height": h,
    }

