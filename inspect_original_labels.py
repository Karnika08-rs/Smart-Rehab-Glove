
from pathlib import Path
from collections import Counter

base_dir = Path(__file__).resolve().parent

image_dir = base_dir / "rawImages"
label_file = base_dir / "objects" / "label.csv"

labels = [
    int(x.strip())
    for x in label_file.read_text().strip().split(",")
    if x.strip()
]

images = list(image_dir.glob("*.png"))

image_numbers = sorted(
    int(p.stem.replace("img", ""))
    for p in images
    if p.stem.startswith("img")
    and p.stem.replace("img", "").isdigit()
)

print("========== ORIGINAL DATASET VERIFICATION ==========")

print("Total labels:", len(labels))
print("Original images:", len(image_numbers))

if len(labels) == 3540:
    blocks = [labels[i:i+885] for i in range(0, 3540, 885)]

    print("\nLabel block lengths:", [len(b) for b in blocks])
    print("All four label blocks identical:",
          all(b == blocks[0] for b in blocks[1:]))

    print("\nOriginal 885-image class distribution:")
    for class_id, count in sorted(Counter(blocks[0]).items()):
        print(f"Class {class_id}: {count}")

missing = sorted(set(range(1, 886)) - set(image_numbers))
extra = sorted(set(image_numbers) - set(range(1, 886)))

print("\nMissing original images:", len(missing))
print("Extra image numbers:", len(extra))
print("First missing numbers:", missing[:20])

print("\n========== VERIFICATION COMPLETE ==========")
