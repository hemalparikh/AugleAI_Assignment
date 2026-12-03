
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from dataset import RoboticArmDataset
from model import RoboticArmCNN


BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = BASE_DIR / "data" / "filtered_images"
ANNOTATION_FILE = BASE_DIR / "data" / "annotations" / "instances.json"

CHECKPOINT_DIR = BASE_DIR / "outputs" / "checkpoints"
LOG_DIR = BASE_DIR / "outputs" / "logs"
METRICS_FILE = LOG_DIR / "training_metrics.csv"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

BATCH_SIZE = 2
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 7

SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.view(-1)
        targets = targets.view(-1)

        intersection = (
            probabilities * targets
        ).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probabilities.sum()
            + targets.sum()
            + self.smooth
        )

        return 1.0 - dice


class CombinedLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):

        bce_loss = self.bce(
            logits,
            targets,
        )

        dice_loss = self.dice(
            logits,
            targets,
        )

        return bce_loss + dice_loss


def calculate_metrics(logits, targets):

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities > 0.5
    ).float()

    predictions = predictions.view(-1)
    targets = targets.view(-1)

    intersection = (
        predictions * targets
    ).sum()

    union = (
        predictions.sum()
        + targets.sum()
        - intersection
    )

    dice = (
        2 * intersection + 1e-6
    ) / (
        predictions.sum()
        + targets.sum()
        + 1e-6
    )

    iou = (
        intersection + 1e-6
    ) / (
        union + 1e-6
    )

    return dice.item(), iou.item()


def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            if training:
                optimizer.zero_grad()

            logits = model(images)

            loss = criterion(
                logits,
                masks,
            )

            if training:
                loss.backward()
                optimizer.step()

            dice, iou = calculate_metrics(
                logits.detach(),
                masks,
            )

            total_loss += loss.item()
            total_dice += dice
            total_iou += iou

    count = max(len(loader), 1)

    return (
        total_loss / count,
        total_dice / count,
        total_iou / count,
    )

def log_sample_images(writer, dataset, epoch):
    """
    Log sample input images and ground-truth masks
    to TensorBoard.
    """
    sample_count = min(3, len(dataset))

    for index in range(sample_count):
        image, mask = dataset[index]

        writer.add_image(
            f"Samples/Image_{index + 1}",
            image,
            epoch,
        )

        writer.add_image(
            f"Samples/GroundTruthMask_{index + 1}",
            mask,
            epoch,
        )

def main():

    base_dataset = RoboticArmDataset(
        image_dir=IMAGE_DIR,
        annotation_file=ANNOTATION_FILE,
        image_size=256,
        augment=False,
    )

    if len(base_dataset) < 2:
        raise ValueError(
            "Need at least 2 annotated images."
        )

    validation_size = max(
        1,
        int(len(base_dataset) * 0.2),
    )

    training_size = (
        len(base_dataset) - validation_size
    )

    split_indices = torch.randperm(
        len(base_dataset),
        generator=torch.Generator().manual_seed(SEED),
    ).tolist()

    train_indices = split_indices[:training_size]
    val_indices = split_indices[training_size:]

    train_dataset = torch.utils.data.Subset(
        RoboticArmDataset(
            image_dir=IMAGE_DIR,
            annotation_file=ANNOTATION_FILE,
            image_size=256,
            augment=True,
        ),
        train_indices,
    )

    val_dataset = torch.utils.data.Subset(
        base_dataset,
        val_indices,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = RoboticArmCNN().to(DEVICE)

    criterion = CombinedLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    writer = SummaryWriter(
        log_dir=str(LOG_DIR / "tensorboard")
    )

    best_val_loss = float("inf")
    early_stop_counter = 0

    with open(
        METRICS_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        csv_writer = csv.writer(csv_file)

        csv_writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "train_dice",
            "val_dice",
            "train_iou",
            "val_iou",
            "learning_rate",
        ])

        for epoch in range(EPOCHS):

            train_loss, train_dice, train_iou = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
            )

            val_loss, val_dice, val_iou = run_epoch(
                model,
                val_loader,
                criterion,
            )

            scheduler.step(val_loss)
            log_sample_images(
            writer,
            train_dataset,
            epoch + 1,
            )

            current_lr = optimizer.param_groups[0]["lr"]

            writer.add_scalar(
                "Loss/Train",
                train_loss,
                epoch + 1,
            )

            writer.add_scalar(
                "Loss/Validation",
                val_loss,
                epoch + 1,
            )

            writer.add_scalar(
                "Dice/Train",
                train_dice,
                epoch + 1,
            )

            writer.add_scalar(
                "Dice/Validation",
                val_dice,
                epoch + 1,
            )

            writer.add_scalar(
                "IoU/Train",
                train_iou,
                epoch + 1,
            )

            writer.add_scalar(
                "IoU/Validation",
                val_iou,
                epoch + 1,
            )

            csv_writer.writerow([
                epoch + 1,
                train_loss,
                val_loss,
                train_dice,
                val_dice,
                train_iou,
                val_iou,
                current_lr,
            ])

            csv_file.flush()

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train Loss: {train_loss:.4f} "
                f"Val Loss: {val_loss:.4f} "
                f"Train Dice: {train_dice:.4f} "
                f"Val Dice: {val_dice:.4f} "
                f"Val IoU: {val_iou:.4f}"
            )

            if val_loss < best_val_loss:

                best_val_loss = val_loss
                early_stop_counter = 0

                torch.save(
                    model.state_dict(),
                    CHECKPOINT_DIR / "best_model.pth",
                )

                print("Best model checkpoint saved.")

            else:

                early_stop_counter += 1

            if early_stop_counter >= PATIENCE:

                print("Early stopping triggered.")
                break

    writer.close()

    print("\nTRAINING COMPLETED")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {CHECKPOINT_DIR / 'best_model.pth'}")
    print(f"Metrics: {METRICS_FILE}")


if __name__ == "__main__":
    main()
