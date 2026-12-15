
import os
import cv2
import torch
import numpy as np
import pandas as pd
import torch.nn as nn

# 1. Define CNN architecture
class GraspCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 10 * 10, 64),
            nn.ReLU(),
            nn.Linear(64, 5)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# 2. Class names
classes = [
    "Large Diameter",
    "Palmar Pinch",
    "Precision Sphere",
    "Precision Disk",
    "Parallel Extension"
]

# 3. Load trained model
model = GraspCNN()
model.load_state_dict(
    torch.load("grasp_classifier_test.pth", map_location="cpu")
)
model.eval()

# 4. Read CSV
df = pd.read_csv("labels.csv")

results = []

# 5. Predict each image
for _, row in df.iterrows():

    path = os.path.join("processed_images", row["image_name"])

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        continue

    image = image.astype(np.float32) / 255.0
    image = torch.tensor(image).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        prediction = torch.argmax(output, dim=1).item()

    results.append({
        "image_name": row["image_name"],
        "actual_label_unverified": row["grasp_name"],
        "predicted_label": classes[prediction]
    })

# 6. Save report
report = pd.DataFrame(results)
report.to_csv("prediction_report.csv", index=False)

print("\nCNN PREDICTION REPORT")
print(report.to_string(index=False))

print("\nReport saved as prediction_report.csv")
print("Total predictions:", len(report))
