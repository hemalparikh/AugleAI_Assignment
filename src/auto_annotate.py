
import json
import cv2
import torch
from pathlib import Path
from ultralytics import YOLOE

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = BASE_DIR / "data" / "filtered_images"
ANNOTATION_DIR = BASE_DIR / "data" / "annotations"
OUTPUT_FILE = ANNOTATION_DIR / "instances.json"
VIS_DIR = BASE_DIR / "outputs" / "visualizations" / "auto_annotations"

ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

PROMPT = "industrial robotic arm"

# YOLOE text-prompt model
MODEL_NAME = "yoloe-11l-seg.pt"

DEVICE = "cpu"

model = YOLOE(MODEL_NAME)

model.set_classes(["industrial robotic arm"])

images = []
annotations = []

image_id = 1
annotation_id = 1

image_files = sorted(IMAGE_DIR.glob("*.jpg"))

print(f"Images to process: {len(image_files)}")
print(f"Using device: {DEVICE}")

for image_path in image_files:

    print(f"\nProcessing: {image_path.name}")

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read image. Skipping.")
        continue

    height, width = image.shape[:2]

    results = model.predict(
        source=image,
        device=DEVICE,
        conf=0.45,
        verbose=False,
    )

    result = results[0]

    if result.masks is None or result.boxes is None:
        print("No mask detected. Skipping.")
        continue

    image_annotations = []

    for mask, box in zip(
        result.masks.xy,
        result.boxes.xyxy.cpu().numpy(),
    ):

        polygon = mask.astype("float32")

        if len(polygon) < 3:
            continue

        x_min = float(box[0])
        y_min = float(box[1])
        x_max = float(box[2])
        y_max = float(box[3])

        bbox = [
            x_min,
            y_min,
            x_max - x_min,
            y_max - y_min,
        ]

        segmentation = [
            polygon.flatten().tolist()
        ]

        area = float(cv2.contourArea(
            polygon.astype("float32")
        ))

        if area <= 0:
            continue

        image_annotations.append({
            "id": annotation_id,
            "image_id": image_id,
            "category_id": 1,
            "bbox": bbox,
            "area": area,
            "segmentation": segmentation,
            "iscrowd": 0,
        })

        annotation_id += 1

    if not image_annotations:
        print("No valid annotations.")
        continue

    images.append({
        "id": image_id,
        "file_name": image_path.name,
        "width": width,
        "height": height,
    })

    annotations.extend(image_annotations)

    # Visualize predicted annotations
    plotted = result.plot()

    output_image = VIS_DIR / image_path.name

    cv2.imwrite(str(output_image), plotted)

    print(
        f"Detected objects: "
        f"{len(image_annotations)}"
    )

    image_id += 1

coco_data = {
    "images": images,
    "annotations": annotations,
    "categories": [
        {
            "id": 1,
            "name": "industrial_robotic_arm",
            "supercategory": "robot",
        }
    ],
}

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
) as file:
    json.dump(coco_data, file, indent=4)

print("\n" + "=" * 50)
print("AUTOMATIC ANNOTATION COMPLETED")
print("=" * 50)
print(f"Images annotated: {len(images)}")
print(f"Objects annotated: {len(annotations)}")
print(f"COCO JSON: {OUTPUT_FILE}")
print(f"Visualizations: {VIS_DIR}")
