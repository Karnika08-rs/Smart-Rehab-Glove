
from pathlib import Path
import csv
from collections import Counter

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader

BASE = Path(__file__).resolve().parent
IMAGE_DIR = BASE / "objects_rebuilt_v2"
CSV_FILE = BASE / "labels_split.csv"
MODEL_FILE = BASE / "best_grasp_cnn.pth"

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Large Diameter",
    "Palmar Pinch",
    "Precision Sphere",
    "Precision Disk",
    "Parallel Extension"
]

# 1. CNN architecture
class GraspCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 5)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# 2. Test dataset
class GraspDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image = Image.open(
            IMAGE_DIR / row["image_name"]
        ).convert("L")

        image = image.resize((40, 40))

        image = torch.tensor(
            list(image.getdata()),
            dtype=torch.float32
        ).reshape(1, 40, 40) / 255.0

        return image, int(row["class_id"])


with CSV_FILE.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

test_rows = [r for r in rows if r["split"] == "test"]

test_loader = DataLoader(
    GraspDataset(test_rows),
    batch_size=32,
    shuffle=False
)

# 3. Load trained model
model = GraspCNN().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_FILE, map_location=DEVICE)
)

model.eval()

# 4. Make predictions
confusion = [[0 for _ in range(5)] for _ in range(5)]

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        for actual, predicted in zip(labels, predictions):
            confusion[actual.item()][predicted.item()] += 1

# 5. Calculate accuracy
total = sum(sum(row) for row in confusion)

correct = sum(
    confusion[i][i] for i in range(5)
)

accuracy = 100 * correct / total

print("\n========== TEST RESULTS ==========")
print("Total test images:", total)
print(f"Test accuracy: {accuracy:.2f}%")

# 6. Classification report
print("\n========== CLASSIFICATION REPORT ==========")
print("Class | Precision | Recall | F1-score")

for i, name in enumerate(CLASS_NAMES):
    tp = confusion[i][i]
    actual = sum(confusion[i])
    predicted = sum(confusion[j][i] for j in range(5))

    precision = tp / predicted if predicted else 0
    recall = tp / actual if actual else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        f"{name}: "
        f"{precision:.3f} | "
        f"{recall:.3f} | "
        f"{f1:.3f}"
    )

# 7. Confusion matrix graph
plt.figure(figsize=(9, 7))
plt.imshow(confusion, interpolation="nearest")
plt.title("CNN Confusion Matrix")
plt.colorbar()

plt.xticks(range(5), CLASS_NAMES, rotation=35, ha="right")
plt.yticks(range(5), CLASS_NAMES)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

for i in range(5):
    for j in range(5):
        plt.text(j, i, confusion[i][j],
                 ha="center", va="center")

plt.tight_layout()
plt.savefig(BASE / "confusion_matrix.png", dpi=300)
plt.show()

print("\nConfusion matrix saved!")
