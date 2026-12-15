
from pathlib import Path
import pandas as pd

base_dir = Path(__file__).resolve().parent

original_file = base_dir / "objects" / "label.csv"
final_file = base_dir / "labels_final.csv"

original_labels = [
    int(x.strip())
    for x in original_file.read_text().strip().split(",")
    if x.strip()
]

final_df = pd.read_csv(final_file)

errors = []

for i, original_class in enumerate(original_labels):
    expected_name = f"img{i + 1}.png"
    expected_class_id = original_class - 1

    row = final_df[final_df["image_name"] == expected_name]

    if len(row) != 1:
        errors.append((expected_name, "Missing or duplicate row"))
        continue

    actual_class_id = int(row.iloc[0]["class_id"])

    if actual_class_id != expected_class_id:
        errors.append((
            expected_name,
            expected_class_id,
            actual_class_id
        ))

print("========== LABEL COMPARISON ==========")
print("Original labels:", len(original_labels))
print("Final CSV rows:", len(final_df))
print("Mismatches:", len(errors))
print("First 20 errors:", errors[:20])

if len(original_labels) == len(final_df) and not errors:
    print("\nSUCCESS: All final labels match the original labels!")
else:
    print("\nWARNING: Label inconsistencies detected!")

print("\n========== CHECK COMPLETE ==========")
