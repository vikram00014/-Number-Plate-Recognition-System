import cv2
import torch
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["figure.dpi"] = 110

results_dir = Path("/kaggle/working/results")
base = Path("/kaggle/input")

import easyocr

reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)

ds3_imgs = list(
    (
        base
        / "datasets/dataclusterlabs/indian-number-plates-dataset/number_plate_images_ocr/number_plate_images_ocr"
    ).glob("*.jpg")
)

print(f"DS3 OCR images: {len(ds3_imgs)}")
print("\n--- OCR on DS3 cropped plate images (these ARE the plate crops) ---")

preds = []
fig, axes = plt.subplots(4, 5, figsize=(22, 16))
fig.suptitle("EasyOCR on DS3 cropped plate images", fontsize=12, fontweight="500")

for idx, (ax, img_path) in enumerate(zip(axes.flatten(), ds3_imgs[:20])):
    img = cv2.imread(str(img_path))
    if img is None:
        ax.axis("off")
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, binarized = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    ocr_out = reader.readtext(
        binarized,
        detail=1,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
    )
    pred = " ".join([row[1] for row in ocr_out if row[2] > 0.25]).strip()
    if not pred:
        pred = "unclear"
    preds.append(pred)

    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.axis("off")
    ax.set_title(
        pred,
        fontsize=8,
        color="#0F6E56",
        fontweight="500" if pred != "unclear" else "normal",
    )

plt.tight_layout()
plt.show()
fig.savefig(str(results_dir / "ocr_ds3_results.jpg"), bbox_inches="tight", dpi=90)
print("Saved: ocr_ds3_results.jpg")

readable = sum(1 for pred in preds if pred != "unclear")
print(f"\n  Plates read successfully : {readable}/{len(preds)}")
print(f"  Read rate                : {round(readable / len(preds) * 100, 1)}%")

print("\n" + "=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)
print(
    """
  MODEL        : YOLOv8n (CNN backbone: CSP-DarkNet + C2f blocks)
  RECOGNITION  : EasyOCR (CNN + BiLSTM + CTC Attention Transformer)
  DATASET      : 10,476 images | Indian + Vehicle plates
  SPLIT        : 70% train / 15% val / 15% test

  DETECTION METRICS (test set, 1572 images):
    mAP@0.5       : 98.14%
    mAP@0.5:0.95  : 81.04%
    Precision     : 98.73%
    Recall        : 95.27%
    Inference     : 3.6ms per image @ 640x640 (T4 GPU)

  CV PREPROCESSING (FA-2 requirement):
    Segmentation  : Otsu threshold, Adaptive threshold,
                    Canny+contour, Region growing
    Corner detect : Harris (1000-1700 pts), Hessian/SIFT (120-200 pts)
    BBox refine   : Harris corners blended 70/30 with YOLO bbox

  AUGMENTATION:
    Albumentations: blur, brightness, rotation, flip, CLAHE
    YOLOv8 built-in: mosaic, HSV, scale, randaugment
"""
)
print("=" * 60)

print("\nFiles saved in /kaggle/working/results/:")
for file in sorted(results_dir.glob("*")):
    size_kb = round(file.stat().st_size / 1024, 1)
    print(f"  {file.name:<40} {size_kb} KB")
