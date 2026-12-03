
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = BASE_DIR / "data" / "annotations" / "instances.json"
IMAGE_DIR = BASE_DIR / "data" / "filtered_images"

with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
    coco = json.load(file)

images = coco.get("images", [])
annotations = coco.get("annotations", [])
categories = coco.get("categories", [])

errors = []
warnings = []

image_ids = {image["id"] for image in images}
annotation_ids = [ann["id"] for ann in annotations]

# Check unique IDs
if len(image_ids) != len(images):
    errors.append("Duplicate image IDs found.")

if len(annotation_ids) != len(set(annotation_ids)):
    errors.append("Duplicate annotation IDs found.")

# Check categories
category_ids = {cat["id"] for cat in categories}

if not categories:
    errors.append("No categories found.")

# Validate images
for image in images:
    filename = image.get("file_name")
    width = image.get("width", 0)
    height = image.get("height", 0)

    if not filename:
        errors.append(f"Image {image.get('id')} has no filename.")
        continue

    image_path = IMAGE_DIR / filename

    if not image_path.exists():
        errors.append(f"Missing image file: {filename}")

    if width <= 0 or height <= 0:
        errors.append(f"Invalid dimensions for image: {filename}")

# Validate annotations
for ann in annotations:
    ann_id = ann.get("id")
    image_id = ann.get("image_id")
    category_id = ann.get("category_id")

    if image_id not in image_ids:
        errors.append(f"Annotation {ann_id}: invalid image_id.")

    if category_id not in category_ids:
        errors.append(f"Annotation {ann_id}: invalid category_id.")

    bbox = ann.get("bbox")

    if not isinstance(bbox, list) or len(bbox) != 4:
        errors.append(f"Annotation {ann_id}: invalid bbox format.")
        continue

    x, y, width, height = bbox

    if width <= 0 or height <= 0:
        errors.append(f"Annotation {ann_id}: bbox has non-positive size.")

    image_info = next(
        (img for img in images if img["id"] == image_id),
        None,
    )

    if image_info:
        img_width = image_info["width"]
        img_height = image_info["height"]

        if x < 0 or y < 0:
            errors.append(f"Annotation {ann_id}: bbox starts outside image.")

        if x + width > img_width or y + height > img_height:
            warnings.append(
                f"Annotation {ann_id}: bbox exceeds image boundaries."
            )

    segmentation = ann.get("segmentation")

    if not isinstance(segmentation, list) or not segmentation:
        errors.append(f"Annotation {ann_id}: missing segmentation.")
        continue

    for polygon in segmentation:
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            errors.append(
                f"Annotation {ann_id}: invalid polygon point count."
            )

    if ann.get("area", 0) <= 0:
        errors.append(f"Annotation {ann_id}: invalid area.")

print("=" * 50)
print("COCO ANNOTATION VALIDATION")
print("=" * 50)

print(f"Images: {len(images)}")
print(f"Annotations: {len(annotations)}")
print(f"Categories: {len(categories)}")
print(f"Errors: {len(errors)}")
print(f"Warnings: {len(warnings)}")

if errors:
    print("\nERRORS:")
    for error in errors:
        print("-", error)

if warnings:
    print("\nWARNINGS:")
    for warning in warnings:
        print("-", warning)

if not errors:
    print("\nValidation passed!")
else:
    print("\nValidation failed. Fix errors before training.")
