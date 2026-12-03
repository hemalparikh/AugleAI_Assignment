
import json
from pathlib import Path

import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

def apply_affine_augmentation(image, mask):
    """
    Apply the same affine transformation to the image
    and segmentation mask.
    """
    height, width = image.shape[:2]

    angle = np.random.uniform(-10, 10)
    scale = np.random.uniform(0.9, 1.1)

    tx = np.random.uniform(-0.05, 0.05) * width
    ty = np.random.uniform(-0.05, 0.05) * height

    center = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        scale,
    )

    matrix[0, 2] += tx
    matrix[1, 2] += ty

    augmented_image = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    augmented_mask = cv2.warpAffine(
        mask,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return augmented_image, augmented_mask
class RoboticArmDataset(Dataset):

    def __init__(
        self,
        image_dir,
        annotation_file,
        image_size=256,
        augment=False,
    ):
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.augment = augment

        with open(
            annotation_file,
            "r",
            encoding="utf-8",
        ) as file:
            coco = json.load(file)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        self.annotations_by_image = {}

        for annotation in self.annotations:
            image_id = annotation["image_id"]

            self.annotations_by_image.setdefault(
                image_id,
                [],
            ).append(annotation)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_info = self.images[index]

        image_path = (
            self.image_dir / image_info["file_name"]
        )

        image = Image.open(image_path).convert("RGB")

        original_width, original_height = image.size

        # Create binary segmentation mask
        mask = Image.new(
            "L",
            (original_width, original_height),
            0,
        )

        draw = ImageDraw.Draw(mask)

        image_annotations = (
            self.annotations_by_image.get(
                image_info["id"],
                [],
            )
        )

        for annotation in image_annotations:

            segmentation = annotation.get(
                "segmentation",
                [],
            )

            for polygon in segmentation:

                points = [
                    (
                        polygon[i],
                        polygon[i + 1],
                    )
                    for i in range(
                        0,
                        len(polygon),
                        2,
                    )
                ]

                if len(points) >= 3:
                    draw.polygon(
                        points,
                        fill=1,
                    )

                       # Apply affine augmentation only during training
        if self.augment:

            image_array = np.asarray(
                image,
                dtype=np.uint8,
            )

            mask_array = np.asarray(
                mask,
                dtype=np.uint8,
            )

            image_array, mask_array = apply_affine_augmentation(
                image_array,
                mask_array,
            )

            image = Image.fromarray(image_array)
            mask = Image.fromarray(mask_array)
        # Resize image and mask
        image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )

        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST,
        )

        # Convert image to normalized tensor
        image_array = np.asarray(
            image,
            dtype=np.float32,
        ) / 255.0

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1)

        # Convert mask to tensor
        mask_array = np.asarray(
            mask,
            dtype=np.float32,
        )

        mask_tensor = torch.from_numpy(
            mask_array
        ).unsqueeze(0)

        return image_tensor, mask_tensor


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    dataset = RoboticArmDataset(
        image_dir=BASE_DIR / "data" / "filtered_images",
        annotation_file=BASE_DIR / "data" / "annotations" / "instances.json",
        image_size=256,
    )

    print(f"Dataset size: {len(dataset)}")

    image, mask = dataset[0]

    print(f"Image tensor shape: {image.shape}")
    print(f"Mask tensor shape: {mask.shape}")
    print(f"Image values: {image.min()} to {image.max()}")
    print(f"Mask values: {mask.unique()}")
