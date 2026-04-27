import os
import cv2
import shutil
import warnings
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
random.seed(42)
np.random.seed(42)

base = Path("/kaggle/input")
out_base = Path("/kaggle/working/dataset")

DS1_TRAIN = base / "datasets/gauravsanwal/indian-licence-plate/licence plate.v1i.darknet/train"
DS1_TEST = base / "datasets/gauravsanwal/indian-licence-plate/licence plate.v1i.darknet/test"
DS2_BASE = base / "datasets/vikaschauhan734/vehicle-number-plate/dataset"
DS3_IMGS = base / "datasets/dataclusterlabs/indian-number-plates-dataset/Indian_Number_Plates/Sample_Images"
DS3_ANNOT = base / "datasets/dataclusterlabs/indian-number-plates-dataset/Annotations/Annotations"
DS3_OCR_I = base / "datasets/dataclusterlabs/indian-number-plates-dataset/number_plate_images_ocr/number_plate_images_ocr"
DS3_OCR_A = base / "datasets/dataclusterlabs/indian-number-plates-dataset/number_plate_annos_ocr/number_plate_annos_ocr"

for split in ["train", "val", "test"]:
    (out_base / split / "images").mkdir(parents=True, exist_ok=True)
    (out_base / split / "labels").mkdir(parents=True, exist_ok=True)
(out_base / "cv_output").mkdir(exist_ok=True)
print("Output folders ready.")


def collect_yolo_pairs(img_dir, lbl_dir=None):
    pairs = []
    img_dir = Path(img_dir)
    exts = [".jpg", ".jpeg", ".png"]
    imgs = [path for path in img_dir.iterdir() if path.suffix.lower() in exts]
    for img in imgs:
        if lbl_dir:
            lbl = Path(lbl_dir) / (img.stem + ".txt")
        else:
            lbl = img.parent / (img.stem + ".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            pairs.append((img, lbl))
    return pairs


pairs = collect_yolo_pairs(DS1_TRAIN)
pairs += collect_yolo_pairs(DS1_TEST)
pairs += collect_yolo_pairs(DS2_BASE / "train" / "images", DS2_BASE / "train" / "labels")
pairs += collect_yolo_pairs(DS2_BASE / "val" / "images", DS2_BASE / "val" / "labels")
pairs += collect_yolo_pairs(DS2_BASE / "test" / "images", DS2_BASE / "test" / "labels")

print(f"Total YOLO pairs collected : {len(pairs)}")

train_p, temp = train_test_split(pairs, test_size=0.30, random_state=42)
val_p, test_p = train_test_split(temp, test_size=0.50, random_state=42)
print(f"Split -> Train:{len(train_p)}  Val:{len(val_p)}  Test:{len(test_p)}")

TARGET = 640


def copy_split(pair_list, split_name):
    ok = 0
    for img_path, lbl_path in pair_list:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.resize(img, (TARGET, TARGET))
        cv2.imwrite(str(out_base / split_name / "images" / img_path.name), img)
        shutil.copy(str(lbl_path), str(out_base / split_name / "labels" / lbl_path.name))
        ok += 1
    return ok


for name, plist in [("train", train_p), ("val", val_p), ("test", test_p)]:
    n_saved = copy_split(plist, name)
    print(f"  {name:5s} -> {n_saved} images saved")

yaml = """path: /kaggle/working/dataset
train: train/images
val:   val/images
test:  test/images
nc: 1
names: ['number_plate']
"""
with open(out_base / "dataset.yaml", "w", encoding="utf-8") as handle:
    handle.write(yaml)
print("dataset.yaml written")


def yolo_to_bbox(line, height, width):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    _, cx, cy, bw, bh = map(float, parts)
    x1 = int((cx - bw / 2) * width)
    y1 = int((cy - bh / 2) * height)
    x2 = int((cx + bw / 2) * width)
    y2 = int((cy + bh / 2) * height)
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def crop_plate(img, lbl_path):
    height, width = img.shape[:2]
    with open(lbl_path, encoding="utf-8") as handle:
        for line in handle:
            bbox = yolo_to_bbox(line, height, width)
            if bbox:
                x1, y1, x2, y2 = bbox
                pad = 10
                crop = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                if crop.size > 0:
                    return crop, bbox
    return None, None


def segment_threshold(gray):
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )
    return otsu, adaptive


def segment_canny(gray):
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)
    if contours:
        plate_contours = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if height > 0 and 1.5 < width / height < 8 and width * height > 500:
                plate_contours.append(contour)
        if plate_contours:
            cv2.drawContours(mask, plate_contours, -1, 255, -1)
        else:
            cv2.drawContours(mask, contours, -1, 255, -1)
    return edges, closed, mask, contours


def region_growing(gray, seed=None):
    if seed is None:
        seed = (gray.shape[1] // 2, gray.shape[0] // 2)
    height, width = gray.shape
    visited = np.zeros((height, width), dtype=bool)
    result = np.zeros((height, width), dtype=np.uint8)
    seed_val = int(gray[seed[1], seed[0]])
    threshold = 25
    stack = [seed]
    while stack:
        x, y = stack.pop()
        if x < 0 or x >= width or y < 0 or y >= height:
            continue
        if visited[y, x]:
            continue
        visited[y, x] = True
        if abs(int(gray[y, x]) - seed_val) <= threshold:
            result[y, x] = 255
            stack.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])
    return result


def harris_corners(gray):
    gray_f = np.float32(gray)
    harris = cv2.cornerHarris(gray_f, blockSize=2, ksize=3, k=0.04)
    harris = cv2.dilate(harris, None)
    corners_img = cv2.cvtColor(gray.copy(), cv2.COLOR_GRAY2BGR)
    corners_img[harris > 0.01 * harris.max()] = [0, 0, 255]
    pts = np.argwhere(harris > 0.01 * harris.max())
    return corners_img, pts


def hessian_corners(gray):
    sift = cv2.SIFT_create(nfeatures=200)
    keypoints = sift.detect(gray, None)
    kp_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    kp_img = cv2.drawKeypoints(
        kp_img,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    pts = np.array([[int(k.pt[1]), int(k.pt[0])] for k in keypoints])
    return kp_img, pts


def refine_bbox_with_corners(orig_bbox, corner_pts, img_shape):
    if corner_pts is None or len(corner_pts) == 0:
        return orig_bbox
    x1, y1, x2, y2 = orig_bbox
    height, width = img_shape[:2]
    margin = 20
    inside = [
        (row, col)
        for (row, col) in corner_pts
        if y1 - margin < row < y2 + margin and x1 - margin < col < x2 + margin
    ]
    if len(inside) < 4:
        return orig_bbox
    rows = [point[0] for point in inside]
    cols = [point[1] for point in inside]
    rx1 = max(0, min(cols))
    ry1 = max(0, min(rows))
    rx2 = min(width, max(cols))
    ry2 = min(height, max(rows))
    fx1 = int(0.7 * x1 + 0.3 * rx1)
    fy1 = int(0.7 * y1 + 0.3 * ry1)
    fx2 = int(0.7 * x2 + 0.3 * rx2)
    fy2 = int(0.7 * y2 + 0.3 * ry2)
    return fx1, fy1, fx2, fy2


sample_pairs = [(img, lbl) for img, lbl in train_p[:30] if cv2.imread(str(img)) is not None][:6]

for idx, (img_path, lbl_path) in enumerate(sample_pairs):
    img = cv2.imread(str(img_path))
    img = cv2.resize(img, (640, 640))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    plate_crop, orig_bbox = crop_plate(img, lbl_path)
    if plate_crop is None:
        continue
    plate_gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

    otsu, adaptive = segment_threshold(plate_gray)
    edges, closed, contour_mask, contours = segment_canny(plate_gray)
    region = region_growing(plate_gray)
    harris_img, harris_pts = harris_corners(plate_gray)
    hessian_img, hessian_pts = hessian_corners(plate_gray)
    refined_bbox = refine_bbox_with_corners(orig_bbox, harris_pts, img.shape)

    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    fig.suptitle(f"CV Pipeline - {img_path.name[:30]}", fontsize=12, fontweight="500")

    vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    axes[0][0].imshow(vis)
    axes[0][0].axis("off")
    x1, y1, x2, y2 = orig_bbox
    rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2, edgecolor="#1D9E75", fc="none")
    axes[0][0].add_patch(rect)
    axes[0][0].set_title("Original + YOLO bbox", fontsize=9)

    axes[0][1].imshow(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))
    axes[0][1].axis("off")
    axes[0][1].set_title("Plate crop", fontsize=9)

    axes[0][2].imshow(otsu, cmap="gray")
    axes[0][2].axis("off")
    axes[0][2].set_title("Otsu threshold", fontsize=9)

    axes[0][3].imshow(edges, cmap="gray")
    axes[0][3].axis("off")
    axes[0][3].set_title("Canny edges", fontsize=9)

    axes[0][4].imshow(contour_mask, cmap="gray")
    axes[0][4].axis("off")
    axes[0][4].set_title("Contour mask", fontsize=9)

    axes[1][0].imshow(adaptive, cmap="gray")
    axes[1][0].axis("off")
    axes[1][0].set_title("Adaptive threshold", fontsize=9)

    axes[1][1].imshow(region, cmap="gray")
    axes[1][1].axis("off")
    axes[1][1].set_title("Region growing", fontsize=9)

    axes[1][2].imshow(cv2.cvtColor(harris_img, cv2.COLOR_BGR2RGB))
    axes[1][2].axis("off")
    axes[1][2].set_title(f"Harris corners ({len(harris_pts)})", fontsize=9)

    axes[1][3].imshow(cv2.cvtColor(hessian_img, cv2.COLOR_BGR2RGB))
    axes[1][3].axis("off")
    axes[1][3].set_title(f"Hessian corners ({len(hessian_pts)})", fontsize=9)

    vis2 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rx1, ry1, rx2, ry2 = refined_bbox
    r1 = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2, edgecolor="red", fc="none", label="original")
    r2 = patches.Rectangle(
        (rx1, ry1),
        rx2 - rx1,
        ry2 - ry1,
        lw=2,
        edgecolor="#1D9E75",
        fc="none",
        linestyle="--",
        label="refined",
    )
    axes[1][4].imshow(vis2)
    axes[1][4].add_patch(r1)
    axes[1][4].add_patch(r2)
    axes[1][4].legend(fontsize=7, loc="upper right")
    axes[1][4].axis("off")
    axes[1][4].set_title("Bbox refinement", fontsize=9)

    plt.tight_layout()
    plt.show()
    cv_out = out_base / "cv_output" / f"cv_{idx}_{img_path.stem}.jpg"
    fig.savefig(str(cv_out), bbox_inches="tight", dpi=80)
    plt.close()

try:
    import albumentations as A

    aug = A.Compose(
        [
            A.RandomBrightnessContrast(p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.Rotate(limit=15, p=0.5),
            A.HorizontalFlip(p=0.3),
            A.CLAHE(p=0.3),
            A.RandomRain(p=0.1),
        ]
    )
    sample_img = cv2.cvtColor(cv2.imread(str(sample_pairs[0][0])), cv2.COLOR_BGR2RGB)
    sample_img = cv2.resize(sample_img, (640, 640))
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle("Augmentation samples", fontsize=11)
    axes[0].imshow(sample_img)
    axes[0].set_title("Original")
    axes[0].axis("off")
    for i in range(1, 5):
        aug_img = aug(image=sample_img)["image"]
        axes[i].imshow(aug_img)
        axes[i].set_title(f"Aug {i}")
        axes[i].axis("off")
    plt.tight_layout()
    plt.show()
    print("Albumentations augmentation ready")
except ImportError:
    print("Albumentations not available - YOLOv8 will handle augmentation internally")

print("\n" + "=" * 55)
print("CELL 1 COMPLETE")
print("=" * 55)
print(f"  Train images : {len(list((out_base / 'train' / 'images').glob('*')))}")
print(f"  Val images   : {len(list((out_base / 'val' / 'images').glob('*')))}")
print(f"  Test images  : {len(list((out_base / 'test' / 'images').glob('*')))}")
print(f"  YAML         : /kaggle/working/dataset/dataset.yaml")
print(f"  CV outputs   : /kaggle/working/dataset/cv_output/")
print("  --> Run Cell 2 for training")

