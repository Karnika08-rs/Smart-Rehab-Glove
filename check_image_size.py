
import os
import cv2
import pandas as pd

df = pd.read_csv("labels.csv")

folder = os.path.join(
    "cncr_object_grasp_dataset-master",
    "objects"
)

print("Checking image dimensions...\n")

for name in df["image_name"]:
    path = os.path.join(folder, name)

    image = cv2.imread(path)

    if image is not None:
        print(name, ":", image.shape)
    else:
        print(name, ": Could not read image")

print("\nImage checking completed!")
