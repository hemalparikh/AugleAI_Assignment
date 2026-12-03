import cv2
import json
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = BASE_DIR / "data" / "filtered_images"
ANNOTATION_DIR = BASE_DIR / "data" / "annotations"

ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = ANNOTATION_DIR / "instances.json"

CATEGORY_ID = 1
CATEGORY_NAME = "industrial_robotic_arm"

annotations = []
images = []

annotation_id = 1
image_id = 1

current_points = []
drawing = False


def mouse_callback(event, x, y, flags, param):
    global current_points

    if event == cv2.EVENT_LBUTTONDOWN:
        current_points.append([x, y])


def annotate_image(image_path):
    global current_points

    current_points = []

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        return None

    height, width = image.shape[:2]

    display = image.copy()

    cv2.namedWindow("Annotation")
    cv2.setMouseCallback("Annotation", mouse_callback)

    print("\nInstructions:")
    print("Left click: Add polygon point")
    print("Enter: Finish polygon")
    print("R: Reset points")
    print("N: Skip image")
    print("Q: Quit")

    while True:
        display = image.copy()

        for point in current_points:
            cv2.circle(
                display,
                tuple(point),
                5,
                (0, 255, 0),
                -1,
            )

        if len(current_points) > 1:
            for i in range(len(current_points) - 1):
                cv2.line(
                    display,
                    tuple(current_points[i]),
                    tuple(current_points[i + 1]),
                    (0, 255, 0),
                    2,
                )

        cv2.imshow("Annotation", display)

        key = cv2.waitKey(1) & 0xFF

        if key == 13:  # Enter
            if len(current_points) >= 3:
                break

        elif key == ord("r"):
            current_points = []

        elif key == ord("n"):
            cv2.destroyWindow("Annotation")
            return None

        elif key == ord("q"):
            cv2.destroyWindow("Annotation")
            return "QUIT"

    cv2.destroyWindow("Annotation")

    xs = [point[0] for point in current_points]
    ys = [point[1] for point in current_points]

    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)

    bbox = [
        x_min,
        y_min,
        x_max - x_min,
        y_max - y_min,
    ]

    area = cv2.contourArea(
        cv2.convexHull(
            __import__("numpy").array(
                current_points,
                dtype="int32",
            )
        )
    )

    segmentation = [
        [
            coordinate
            for point in current_points
            for coordinate in point
        ]
    ]

    return {
        "bbox": bbox,
        "area": float(area),
        "segmentation": segmentation,
        "width": width,
        "height": height,
    }


def main():
    global annotation_id, image_id

    image_files = sorted(
        IMAGE_DIR.glob("*.jpg")
    )

    print(f"Images available: {len(image_files)}")

    for image_path in image_files:

        print(f"\nAnnotating: {image_path.name}")

        result = annotate_image(image_path)

        if result == "QUIT":
            break

        if result is None:
            continue

        images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": result["width"],
            "height": result["height"],
        })

        annotations.append({
            "id": annotation_id,
            "image_id": image_id,
            "category_id": CATEGORY_ID,
            "bbox": result["bbox"],
            "area": result["area"],
            "segmentation": result["segmentation"],
            "iscrowd": 0,
        })

        image_id += 1
        annotation_id += 1

        data = {
            "images": images,
            "annotations": annotations,
            "categories": [
                {
                    "id": CATEGORY_ID,
                    "name": CATEGORY_NAME,
                    "supercategory": "robot",
                }
            ],
        }

        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(data, file, indent=4)

        print("Annotation saved.")

    cv2.destroyAllWindows()

    print("\nANNOTATION COMPLETED")
    print(f"Total annotated images: {len(annotations)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()