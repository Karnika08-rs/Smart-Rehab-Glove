
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent

df = pd.read_csv(BASE / "labels_final.csv")

# Identify original image IDs
df["source_id"] = (
    (df["image_name"].str.extract(r"(\d+)")[0].astype(int) - 1)
    % 885
) + 1

# One row per original image
groups = df.drop_duplicates("source_id")[
    ["source_id", "class_id", "grasp_name"]
].copy()

# First separate 20% for testing
train_val, test = train_test_split(
    groups,
    test_size=0.20,
    random_state=42,
    stratify=groups["class_id"]
)

# Divide remaining data into 70% training and 10% validation
train, val = train_test_split(
    train_val,
    test_size=0.125,
    random_state=42,
    stratify=train_val["class_id"]
)

train_ids = set(train["source_id"])
val_ids = set(val["source_id"])
test_ids = set(test["source_id"])

def assign_split(source_id):
    if source_id in train_ids:
        return "train"
    elif source_id in val_ids:
        return "validation"
    return "test"

df["split"] = df["source_id"].map(assign_split)

# Save separately; preserve the old split
output = BASE / "labels_split_fresh.csv"

df.drop(columns=["source_id"]).to_csv(output, index=False)

print("========== NEW DATASET SPLIT ==========")
print("Training original images:", len(train))
print("Validation original images:", len(val))
print("Testing original images:", len(test))

print("\nImage counts:")
print(df["split"].value_counts())

print("\nClass distribution:")
print(pd.crosstab(df["grasp_name"], df["split"]))

print("\nSaved to:", output)
