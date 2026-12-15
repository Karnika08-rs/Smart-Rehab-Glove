
import os
import csv
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

# Automatically locate the folder containing this Python script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_FOLDER = os.path.join(BASE_DIR, "objects_rebuilt_v2")
CSV_FILE = os.path.join(BASE_DIR, "labels_split.csv")

V1_CHECKPOINT = os.path.join(BASE_DIR, "best_resnet18.pth")
V2_CHECKPOINT = os.path.join(BASE_DIR, "best_resnet18_v2.pth")

CLASS_NAMES = [
    "Large Diameter",
    "Palmar Pinch",
    "Precision Sphere",
    "Precision Disk",
    "Parallel Extension"
]

NUM_CLASSES = 5
BATCH_SIZE = 32

# ==========================================
# 2. LOAD TEST DATA
# ==========================================

class GraspDataset(Dataset):

    def __init__(self, rows, image_size):

        self.rows = rows

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image_path = os.path.join(
            IMAGE_FOLDER,
            row["image_name"]
        )

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        label = int(row["class_id"])

        return image, label


# Read CSV
with open(CSV_FILE, "r", newline="") as file:

    reader = csv.DictReader(file)

    required = {"image_name", "class_id", "split"}

    if not required.issubset(reader.fieldnames or []):
        raise ValueError(
            "CSV must contain image_name, class_id and split columns."
        )

    test_rows = [
        row for row in reader
        if row["split"].strip().lower() == "test"
    ]

print("Test images:", len(test_rows))

if len(test_rows) == 0:
    raise ValueError("No test images found in labels_split.csv")

# ==========================================
# 3. LOAD MODEL CHECKPOINT
# ==========================================

def load_model(checkpoint_path, version):

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    model = models.resnet18(weights=None)

    if version == "V1":

        model.fc = nn.Linear(512, NUM_CLASSES)

    else:

        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(512, NUM_CLASSES)
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if isinstance(checkpoint, nn.Module):

        model = checkpoint

    else:

        if isinstance(checkpoint, dict):

            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]

            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]

            elif "model" in checkpoint and isinstance(
                checkpoint["model"], dict
            ):
                state_dict = checkpoint["model"]

            else:
                state_dict = checkpoint

        else:
            raise ValueError("Unknown checkpoint format")

        # Remove DataParallel prefix if present
        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

        model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    print(version, "checkpoint loaded successfully!")

    return model


# ==========================================
# 4. CALCULATE PERFORMANCE METRICS
# ==========================================

def calculate_metrics(confusion):

    total = confusion.sum()

    accuracy = np.trace(confusion) / total

    precision_list = []
    recall_list = []
    f1_list = []
    support_list = []

    for i in range(NUM_CLASSES):

        tp = confusion[i, i]

        actual = confusion[i, :].sum()
        predicted = confusion[:, i].sum()

        precision = tp / predicted if predicted else 0
        recall = tp / actual if actual else 0

        if precision + recall:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0

        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)
        support_list.append(actual)

    macro_f1 = np.mean(f1_list)

    weighted_f1 = np.average(
        f1_list,
        weights=support_list
    )

    return {
        "accuracy": accuracy,
        "precision": precision_list,
        "recall": recall_list,
        "f1": f1_list,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# ==========================================
# 5. EVALUATE MODEL
# ==========================================

def evaluate_model(model, version, image_size):

    dataset = GraspDataset(test_rows, image_size)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=int
    )

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy()
            ):

                confusion[actual, predicted] += 1

    metrics = calculate_metrics(confusion)

    print("\n==========", version, "RESULTS ==========")

    print("Correct predictions:", correct)
    print("Total test images:", total)

    print(
        "Test Accuracy: {:.2f}%".format(
            metrics["accuracy"] * 100
        )
    )

    print(
        "Macro F1-score: {:.4f}".format(
            metrics["macro_f1"]
        )
    )

    print(
        "Weighted F1-score: {:.4f}".format(
            metrics["weighted_f1"]
        )
    )

    print("\nCLASS-WISE PERFORMANCE")

    for i, name in enumerate(CLASS_NAMES):

        print("\n", name)

        print(
            "Precision: {:.2f}%".format(
                metrics["precision"][i] * 100
            )
        )

        print(
            "Recall: {:.2f}%".format(
                metrics["recall"][i] * 100
            )
        )

        print(
            "F1-score: {:.4f}".format(
                metrics["f1"][i]
            )
        )

    print("\nConfusion Matrix:")
    print(confusion)

    # Save confusion matrix image
    plt.figure(figsize=(9, 7))

    plt.imshow(confusion, cmap="viridis")

    plt.title(version + " Confusion Matrix")

    plt.colorbar()

    plt.xticks(
        range(NUM_CLASSES),
        CLASS_NAMES,
        rotation=35,
        ha="right"
    )

    plt.yticks(
        range(NUM_CLASSES),
        CLASS_NAMES
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):

            plt.text(
                j, i,
                str(confusion[i, j]),
                ha="center",
                va="center",
                color="white"
            )

    plt.tight_layout()

    plt.savefig(
        version.lower() + "_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return metrics


# ==========================================
# 6. RUN BOTH MODELS
# ==========================================

print("\nLoading ResNet18 V1...")

model_v1 = load_model(
    V1_CHECKPOINT,
    "V1"
)

print("\nLoading ResNet18 V2...")

model_v2 = load_model(
    V2_CHECKPOINT,
    "V2"
)

results_v1 = evaluate_model(
    model_v1,
    "V1",
    224
)

results_v2 = evaluate_model(
    model_v2,
    "V2",
    192
)

# ==========================================
# 7. FINAL COMPARISON
# ==========================================

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    "\nV1 Accuracy: {:.2f}%".format(
        results_v1["accuracy"] * 100
    )
)

print(
    "V2 Accuracy: {:.2f}%".format(
        results_v2["accuracy"] * 100
    )
)

print(
    "\nV1 Macro F1: {:.4f}".format(
        results_v1["macro_f1"]
    )
)

print(
    "V2 Macro F1: {:.4f}".format(
        results_v2["macro_f1"]
    )
)

print(
    "\nV1 Weighted F1: {:.4f}".format(
        results_v1["weighted_f1"]
    )
)

print(
    "V2 Weighted F1: {:.4f}".format(
        results_v2["weighted_f1"]
    )
)

if results_v2["macro_f1"] > results_v1["macro_f1"]:

    print("\nV2 has better Macro F1-score.")

elif results_v1["macro_f1"] > results_v2["macro_f1"]:

    print("\nV1 has better Macro F1-score.")

else:

    print("\nBoth models have equal Macro F1-score.")

print("\nEvaluation completed!")
print("Confusion matrices saved successfully.")
