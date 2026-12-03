
from pathlib import Path
import math

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_ROOT / "data" / "images"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

if not image_paths:
    raise RuntimeError("No JPG images found in data/images")

# Display up to 25 images per contact sheet.
images_per_sheet = 25
columns = 5
cell_width = 240
cell_height = 180

for sheet_index in range(
    math.ceil(len(image_paths) / images_per_sheet)
):
    batch = image_paths[
        sheet_index * images_per_sheet:
        (sheet_index + 1) * images_per_sheet
    ]

    rows = math.ceil(len(batch) / columns)

    sheet = (
        255
        * __import__("numpy").ones(
            (rows * cell_height, columns * cell_width, 3),
            dtype="uint8",
        )
    )

    for index, image_path in enumerate(batch):
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Unreadable image: {image_path.name}")
            continue

        image = cv2.resize(image, (220, 140))

        row = index // columns
        column = index % columns

        y = row * cell_height
        x = column * cell_width

        sheet[y:y + 140, x:x + 220] = image

        label = image_path.name

        cv2.putText(
            sheet,
            label,
            (x + 5, y + 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
        )

    output_path = OUTPUT_DIR / (
        f"contact_sheet_{sheet_index + 1}.jpg"
    )

    cv2.imwrite(str(output_path), sheet)

    print(f"Created: {output_path}")

print(f"\nTotal images: {len(image_paths)}")
print("Dataset inspection contact sheets created.")
