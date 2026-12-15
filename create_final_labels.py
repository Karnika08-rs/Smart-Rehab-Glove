
from pathlib import Path
import csv
from collections import Counter

BASE = Path(__file__).resolve().parent
LABEL_FILE = BASE / "objects" / "label.csv"
IMAGE_DIR = BASE / "objects_rebuilt_v2"
OUTPUT = BASE / "labels_final.csv"

CLASS_NAMES = {
    1: "Large Diameter",
    2: "Palmar Pinch",
    3: "Precision Sphere",
    4: "Precision Disk",
    5: "Parallel Extension"
}

labels = [
    int(x.strip())
    for x in LABEL_FILE.read_text().strip().split(",")
    if x.strip()
]

rows = []

for image_number in range(1, 3541):
    image_path = IMAGE_DIR / f"img{image_number}.png"

    if not image_path.exists():
        print("Missing:", image_path.name)
        continue

    original_index = (image_number - 1) % 885
    original_label = labels[original_index]

    rows.append({
        "image_name": image_path.name,
        "class_id": original_label - 1,
        "grasp_name": CLASS_NAMES[original_label]
    })

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image_name", "class_id", "grasp_name"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nFinal label generation completed!")
print("Total images:", len(rows))
print("Class distribution:")

for name, count in sorted(
    Counter(row["grasp_name"] for row in rows).items()
):
    print(name, ":", count)

print("Saved to:", OUTPUT)
