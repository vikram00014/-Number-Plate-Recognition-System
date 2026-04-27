import os
import cv2
import torch
import shutil
import warnings
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import xml.etree.ElementTree as ET

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
random.seed(42)

out_base = Path("/kaggle/working/dataset")
results_dir = Path("/kaggle/working/results")
results_dir.mkdir(exist_ok=True)

print(f"GPU available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU           : {torch.cuda.get_device_name(0)}")

os.system("pip install ultralytics easyocr -q")
from ultralytics import YOLO
import easyocr

print("\n" + "=" * 55)
print("TRAINING YOLOv8n - PLATE DETECTION")
print("=" * 55)

model = YOLO("yolov8n.pt")

train_results = model.train(
    data=str(out_base / "dataset.yaml"),
    epochs=30,
    imgsz=640,
    batch=16,
    name="anpr_detection",
    project="/kaggle/working/runs",
    device=0 if torch.cuda.is_available() else "cpu",
    augment=True,
    patience=10,
    save=True,
    verbose=True,
)

best_model_path = "/kaggle/working/runs/anpr_detection/weights/best.pt"
print(f"\nBest model saved: {best_model_path}")

print("\n" + "=" * 55)
print("VALIDATION ON TEST SET")
print("=" * 55)

trained_model = YOLO(best_model_path)
val_metrics = trained_model.val(
    data=str(out_base / "dataset.yaml"),
    split="test",
    imgsz=640,
    device=0 if torch.cuda.is_available() else "cpu",
)

map50 = round(float(val_metrics.box.map50), 4)
map5095 = round(float(val_metrics.box.map), 4)
precision = round(float(val_metrics.box.mp), 4)
recall = round(float(val_metrics.box.mr), 4)

print(f"\n  mAP@0.5       : {map50}")
print(f"  mAP@0.5:0.95  : {map5095}")
print(f"  Precision     : {precision}")
print(f"  Recall        : {recall}")

print("\n" + "=" * 55)
print("LOADING EasyOCR (CNN + LSTM + Attention)")
print("=" * 55)
reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
print("EasyOCR ready")

test_imgs = list((out_base / "test" / "images").glob("*.jpg"))[:12]
test_imgs += list((out_base / "test" / "images").glob("*.png"))[: max(0, 12 - len(test_imgs))]
test_imgs = test_imgs[:12]

ocr_results = []

fig, axes = plt.subplots(3, 4, figsize=(22, 14))
fig.suptitle("End-to-End ANPR: Detect - Crop - OCR", fontsize=13, fontweight="500")

for ax, img_path in zip(axes.flatten(), test_imgs):
    img = cv2.imread(str(img_path))
    if img is None:
        ax.axis("off")
        continue
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    height, width = img.shape[:2]
    plate_text = "No plate"
    conf_val = 0.0

    det = trained_model(img, verbose=False)[0]

    if det.boxes and len(det.boxes) > 0:
        box = det.boxes[0]
        conf_val = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1 - 5), max(0, y1 - 5)
        x2, y2 = min(width, x2 + 5), min(height, y2 + 5)

        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            crop_up = cv2.resize(crop_gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            _, crop_bin = cv2.threshold(crop_up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ocr_out = reader.readtext(
                crop_bin,
                detail=1,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
            )
            plate_text = " ".join([row[1] for row in ocr_out if row[2] > 0.2]).strip()
            if not plate_text:
                plate_text = "unclear"

        img_draw = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2RGB)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (29, 158, 117), 2)
        cv2.putText(
            img_draw,
            plate_text,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (29, 158, 117),
            2,
        )
        img_rgb = img_draw

        ocr_results.append(
            {"image": img_path.name, "plate": plate_text, "conf": round(conf_val, 2)}
        )

    ax.imshow(img_rgb)
    ax.axis("off")
    ax.set_title(f"{plate_text}  ({round(conf_val, 2)})", fontsize=8, color="#0F6E56")

plt.tight_layout()
plt.show()
fig.savefig(str(results_dir / "inference_results.jpg"), bbox_inches="tight", dpi=90)
print("\nInference grid saved")

base = Path("/kaggle/input")
ds3_ocr_imgs = list(
    (
        base
        / "datasets/dataclusterlabs/indian-number-plates-dataset/number_plate_images_ocr/number_plate_images_ocr"
    ).glob("*.jpg")
)
ds3_ocr_anns = list(
    (
        base
        / "datasets/dataclusterlabs/indian-number-plates-dataset/number_plate_annos_ocr/number_plate_annos_ocr"
    ).glob("*.xml")
)

print("\n" + "=" * 55)
print(f"CHARACTER ACCURACY on {len(ds3_ocr_imgs)} OCR images")
print("=" * 55)


def levenshtein(s1, s2):
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for c1 in s1:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[-1] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


ann_map = {item.stem: item for item in ds3_ocr_anns}
char_acc_list = []
correct_plates = 0
total_plates = 0

for img_path in ds3_ocr_imgs[:20]:
    img = cv2.imread(str(img_path))
    if img is None:
        continue

    gt_text = ""
    xml_path = ann_map.get(img_path.stem)
    if xml_path:
        try:
            tree = ET.parse(str(xml_path))
            root = tree.getroot()
            node = root.find(".//plate_text") or root.find(".//name")
            if node is not None:
                gt_text = node.text.strip().upper().replace(" ", "")
        except Exception:
            pass

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, binarized = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ocr_out = reader.readtext(
        binarized,
        detail=1,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    )
    pred = "".join([row[1] for row in ocr_out if row[2] > 0.2]).upper().replace(" ", "")

    total_plates += 1
    if gt_text:
        dist = levenshtein(pred, gt_text)
        max_len = max(len(pred), len(gt_text), 1)
        c_acc = round((1 - dist / max_len) * 100, 1)
        char_acc_list.append(c_acc)
        if pred == gt_text:
            correct_plates += 1
        print(f"  GT:{gt_text:12s}  PRED:{pred:12s}  char_acc={c_acc}%")
    else:
        print(f"  {img_path.name:35s}  PRED:{pred}  (no GT text in XML)")

if char_acc_list:
    print(f"\n  Avg character accuracy : {round(np.mean(char_acc_list), 1)}%")
    print(f"  Full plate accuracy    : {correct_plates}/{total_plates}")

results_csv = Path("/kaggle/working/runs/anpr_detection/results.csv")
if results_csv.exists():
    import pandas as pd

    df = pd.read_csv(results_csv)
    df.columns = [column.strip() for column in df.columns]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Training curves - YOLOv8n ANPR", fontsize=12)

    loss_col = "train/box_loss" if "train/box_loss" in df.columns else None
    if loss_col:
        axes[0].plot(df["train/box_loss"], color="#378ADD", label="train box loss")
        if "val/box_loss" in df.columns:
            axes[0].plot(df["val/box_loss"], color="#D85A30", label="val box loss")
        axes[0].set_title("Box loss")
        axes[0].legend()

    if "metrics/mAP50(B)" in df.columns:
        axes[1].plot(df["metrics/mAP50(B)"], color="#1D9E75")
        axes[1].set_title("mAP@0.5")

    if "metrics/precision(B)" in df.columns:
        axes[2].plot(df["metrics/precision(B)"], color="#7F77DD", label="precision")
        if "metrics/recall(B)" in df.columns:
            axes[2].plot(df["metrics/recall(B)"], color="#D85A30", label="recall")
        axes[2].set_title("Precision / Recall")
        axes[2].legend()

    plt.tight_layout()
    plt.show()
    fig.savefig(str(results_dir / "training_curves.jpg"), bbox_inches="tight")
    print("Training curves saved")

if ocr_results:
    print("\n--- OCR Results Summary ---")
    print(f"  {'Image':<35} {'Plate Text':<15} {'Conf'}")
    print("  " + "-" * 58)
    for row in ocr_results:
        print(f"  {row['image']:<35} {row['plate']:<15} {row['conf']}")

if Path(best_model_path).exists():
    shutil.copy(best_model_path, str(results_dir / "anpr_best.pt"))
    print(f"\nModel saved: /kaggle/working/results/anpr_best.pt")

print("\n" + "=" * 55)
print("CELL 2 COMPLETE")
print("=" * 55)
print(f"  Detection mAP@0.5    : {map50}")
print(f"  Detection mAP@0.5:95 : {map5095}")
print(f"  Precision            : {precision}")
print(f"  Recall               : {recall}")
if char_acc_list:
    print(f"  Char accuracy (OCR)  : {round(np.mean(char_acc_list), 1)}%")
print(f"\n  Inference  : /kaggle/working/results/inference_results.jpg")
print(f"  Curves     : /kaggle/working/results/training_curves.jpg")
print(f"  Model      : /kaggle/working/results/anpr_best.pt")
print("=" * 55)

