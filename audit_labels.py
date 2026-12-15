
import os
import pandas as pd

# Use the folder containing this Python script
base_folder = os.path.dirname(os.path.abspath(__file__))

image_folder = os.path.join(base_folder, "objects_rebuilt_v2")
csv_file = os.path.join(base_folder, "labels_final.csv")

# Check folders
if not os.path.isdir(image_folder):
    print("ERROR: Image folder not found:", image_folder)
    raise SystemExit

if not os.path.isfile(csv_file):
    print("ERROR: Labels file not found:", csv_file)
    raise SystemExit

# Read labels
df = pd.read_csv(csv_file)

required_columns = ["image_name", "class_id", "grasp_name"]

if not all(col in df.columns for col in required_columns):
    print("ERROR: CSV columns are incorrect!")
    raise SystemExit

# Check image files
valid_images = []
missing_images = []

for name in df["image_name"]:
    path = os.path.join(image_folder, str(name))

    if os.path.isfile(path):
        valid_images.append(name)
    else:
        missing_images.append(name)

print("\n===== LABEL AUDIT =====")
print("Total CSV entries:", len(df))
print("Images found:", len(valid_images))
print("Images missing:", len(missing_images))

print("\nClass distribution:")
print(df["grasp_name"].value_counts())

print("\nClass ID mapping:")
print(df.groupby("class_id")["grasp_name"].unique())

print("\nMissing images:")
print(missing_images[:20])

print("\nAudit completed!")

