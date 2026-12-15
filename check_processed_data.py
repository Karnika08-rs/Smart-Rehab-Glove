
import os
import pandas as pd

image_folder = "processed_images"

df = pd.read_csv("labels.csv")

print("Processed images:", len(os.listdir(image_folder)))
print("Label entries:", len(df))

print("\nChecking labelled images:")

for filename in df["image_name"]:
    path = os.path.join(image_folder, filename)

    if os.path.exists(path):
        print(filename, "- Found")
    else:
        print(filename, "- Missing")

print("\nData checking completed!")
