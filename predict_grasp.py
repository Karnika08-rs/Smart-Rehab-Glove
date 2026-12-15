
import cv2
import torch
import numpy as np
import torch.nn as nn

# CNN architecture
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


# Class names
classes = [
    "Large Diameter",
    "Palmar Pinch",
    "Precision Sphere",
    "Precision Disk",
    "Parallel Extension"
]

# Load saved model
model = GraspCNN()
model.load_state_dict(
    torch.load("grasp_classifier_test.pth", map_location="cpu")
)
model.eval()

# Load test image
image = cv2.imread(
    "processed_images/img1.png",
    cv2.IMREAD_GRAYSCALE
)

image = image.astype(np.float32) / 255.0
image = torch.tensor(image).unsqueeze(0).unsqueeze(0)

# Prediction
with torch.no_grad():
    output = model(image)
    prediction = torch.argmax(output, dim=1).item()

print("Predicted grasp:", classes[prediction])
print("Prediction completed!")
