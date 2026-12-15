
from pathlib import Path
import csv

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

RECOVERED_FILE = BASE_DIR / "labels_recovered.csv"
MANUAL_FILE = PROJECT_DIR / "labels.csv"
OUTPUT_FILE = PROJECT_DIR / "label_comparison.csv"

def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return {
            row["image_name"]: row
            for row in csv.DictReader(f)
        }

recovered = read_csv(RECOVERED_FILE)
manual = read_csv(MANUAL_FILE)

comparison = []

for image_name, manual_row in manual.items():
    recovered_row = recovered.get(image_name)

    if recovered_row is None:
        status = "Image not found in recovered labels"
        recovered_class = ""
        recovered_name = ""
    else:
        recovered_class = recovered_row["class_id"]
        recovered_name = recovered_row["grasp_name"]

        if manual_row["class_id"] == recovered_class:
            status = "MATCH"
        else:
            status = "MISMATCH"

    comparison.append({
        "image_name": image_name,
        "manual_class": manual_row["class_id"],
        "manual_grasp": manual_row["grasp_name"],
        "recovered_class": recovered_class,
        "recovered_grasp": recovered_name,
        "status": status
    })

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_name",
            "manual_class",
            "manual_grasp",
            "recovered_class",
            "recovered_grasp",
            "status"
        ]
    )
    writer.writeheader()
    writer.writerows(comparison)

matches = sum(r["status"] == "MATCH" for r in comparison)
mismatches = sum(r["status"] == "MISMATCH" for r in comparison)

print("\n========== LABEL COMPARISON ==========")
print("Manual labels:", len(manual))
print("Recovered labels:", len(recovered))
print("Matching labels:", matches)
print("Mismatching labels:", mismatches)

for row in comparison:
    print(
        row["image_name"],
        "| Manual:", row["manual_grasp"],
        "| Recovered:", row["recovered_grasp"],
        "|", row["status"]
    )

print("\nComparison saved to:", OUTPUT_FILE)
