
from pathlib import Path
import json
import shutil
import csv

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = PROJECT_ROOT / "data" / "images"
FILTERED_DIR = PROJECT_ROOT / "data" / "filtered_images"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

METADATA_PATH = RAW_DIR / "dataset_metadata.json"

FILTERED_DIR.mkdir(parents=True, exist_ok=True)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

kept_images = []
review_records = []

print("=" * 60)
print("INDUSTRIAL ROBOTIC ARM DATASET REVIEW")
print("=" * 60)
print("Y = Keep image")
print("N = Reject image")
print("Q = Quit review")
print("=" * 60)

for index, item in enumerate(metadata, start=1):

    filename = item.get("filename")

    if not filename:
        continue

    image_path = IMAGE_DIR / filename

    if not image_path.exists():
        print(f"Missing image: {filename}")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Unreadable image: {filename}")
        continue

    # Resize large images for comfortable viewing.
    screen_width = 1100
    screen_height = 750

    height, width = image.shape[:2]

    scale = min(
        screen_width / width,
        screen_height / height,
        1.0,
    )

    display_image = cv2.resize(
        image,
        (
            int(width * scale),
            int(height * scale),
        ),
    )

    cv2.putText(
        display_image,
        f"{index}/{len(metadata)} - {filename}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        display_image,
        "Y: Keep | N: Reject | Q: Quit",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    cv2.imshow("Dataset Review", display_image)

    key = cv2.waitKey(0) & 0xFF

    if key == ord("q"):
        print("Review stopped by user.")
        break

    if key == ord("y"):
        destination = FILTERED_DIR / filename

        shutil.copy2(
            image_path,
            destination,
        )

        kept_images.append(item)

        review_records.append({
            "filename": filename,
            "decision": "keep",
        })

        print(f"KEEP: {filename}")

    elif key == ord("n"):
        review_records.append({
            "filename": filename,
            "decision": "reject",
        })

        print(f"REJECT: {filename}")

    else:
        print("Invalid key. Use Y, N, or Q.")

cv2.destroyAllWindows()

# Save reviewed image metadata.
filtered_metadata_path = (
    RAW_DIR / "filtered_metadata.json"
)

with open(
    filtered_metadata_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        kept_images,
        file,
        indent=4,
        ensure_ascii=False,
    )

# Save review decisions.
review_csv_path = RAW_DIR / "image_review.csv"

with open(
    review_csv_path,
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["filename", "decision"],
    )

    writer.writeheader()
    writer.writerows(review_records)

print("\n" + "=" * 60)
print("IMAGE REVIEW COMPLETED")
print("=" * 60)

print(f"Images kept: {len(kept_images)}")
print(f"Filtered image directory: {FILTERED_DIR}")
print(f"Filtered metadata: {filtered_metadata_path}")
print(f"Review log: {review_csv_path}")
