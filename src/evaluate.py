
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split
from dataset import RoboticArmDataset
from model import RoboticArmCNN


# ---------------- CONFIGURATION ----------------
IMAGE_DIR = "data/filtered_images"
ANNOTATION_FILE = "data/annotations/instances.json"
CHECKPOINT_PATH = "outputs/checkpoints/best_model.pth"
OUTPUT_DIR = "outputs/visualizations/evaluation"

IMAGE_SIZE = 256
BATCH_SIZE = 2
DEVICE = torch.device("cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------- LOAD DATASET ----------------
dataset = RoboticArmDataset(
    image_dir=IMAGE_DIR,
    annotation_file=ANNOTATION_FILE,
    image_size=IMAGE_SIZE
)

validation_size = max(1, int(len(dataset) * 0.2))
training_size = len(dataset) - validation_size

_, validation_dataset = random_split(
    dataset,
    [training_size, validation_size],
    generator=torch.Generator().manual_seed(42)
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ---------------- LOAD MODEL ----------------
model = RoboticArmCNN().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.eval()


# ---------------- EVALUATION ----------------
total_intersection = 0
total_union = 0
total_predicted = 0
total_ground_truth = 0

image_count = 0

dice_scores = []
iou_scores = []

print("\nStarting model evaluation...\n")

with torch.no_grad():

    for images, masks in validation_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        probabilities = torch.sigmoid(outputs)
        predictions = (probabilities > 0.5).float()

        for i in range(images.size(0)):

            pred = predictions[i, 0].cpu().numpy()
            mask = masks[i, 0].cpu().numpy()
            image = images[i].cpu().numpy().transpose(1, 2, 0)

            intersection = np.logical_and(pred, mask).sum()
            union = np.logical_or(pred, mask).sum()

            pred_area = pred.sum()
            mask_area = mask.sum()

            dice = (2 * intersection) / (
                pred_area + mask_area + 1e-8
            )

            iou = intersection / (union + 1e-8)

            dice_scores.append(dice)
            iou_scores.append(iou)

            total_intersection += intersection
            total_union += union
            total_predicted += pred_area
            total_ground_truth += mask_area

            # Save visualization
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))

            axes[0].imshow(np.clip(image, 0, 1))
            axes[0].set_title("Original Image")

            axes[1].imshow(mask, cmap="gray")
            axes[1].set_title("Ground Truth")

            axes[2].imshow(pred, cmap="gray")
            axes[2].set_title("Model Prediction")

            overlay = image.copy()
            overlay[pred > 0] = [1, 0, 0]
            overlay[mask > 0] = [0, 1, 0]

            axes[3].imshow(np.clip(overlay, 0, 1))
            axes[3].set_title("Overlay (GT: Green, Pred: Red)")

            for ax in axes:
                ax.axis("off")

            plt.tight_layout()

            save_path = os.path.join(
                OUTPUT_DIR,
                f"evaluation_{image_count + 1}.png"
            )

            plt.savefig(save_path, dpi=150)
            plt.close()

            image_count += 1

            print(
                f"Image {image_count}: "
                f"Dice = {dice:.4f}, IoU = {iou:.4f}"
            )


# ---------------- FINAL METRICS ----------------
overall_dice = (
    2 * total_intersection
) / (
    total_predicted + total_ground_truth + 1e-8
)

overall_iou = total_intersection / (total_union + 1e-8)

mean_dice = np.mean(dice_scores)
mean_iou = np.mean(iou_scores)

print("\n" + "=" * 50)
print("MODEL EVALUATION COMPLETED")
print("=" * 50)

print(f"Validation Images: {image_count}")
print(f"Mean Dice Score: {mean_dice:.4f}")
print(f"Mean IoU Score: {mean_iou:.4f}")
print(f"Overall Dice Score: {overall_dice:.4f}")
print(f"Overall IoU Score: {overall_iou:.4f}")

print(f"\nVisualizations saved in: {OUTPUT_DIR}")
