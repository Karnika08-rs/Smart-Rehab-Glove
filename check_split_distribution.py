from pathlib import Path
import csv
from collections import Counter

BASE = Path(__file__).resolve().parent
CSV_FILE = BASE / "labels_split.csv"

with CSV_FILE.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for split in ["train", "validation", "test"]:
    print(f"\n{split.upper()} DATASET")

    split_rows = [r for r in rows if r["split"] == split]

    counts = Counter(r["grasp_name"] for r in split_rows)

    for class_name, count in sorted(counts.items()):
        print(f"{class_name}: {count}")

    print("Total:", len(split_rows))