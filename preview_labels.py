from pathlib import Path
from PIL import Image, ImageDraw
import csv
import random

BASE = Path(__file__).resolve().parent
IMAGE_DIR = BASE / "objects_rebuilt_v2"
CSV_FILE = BASE / "labels_final.csv"
OUTPUT = BASE / "label_preview.png"

random.seed(42)

with CSV_FILE.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Select only original images (img1 to img885)
classes = {}

for row in rows:
    number = int(row["image_name"].replace("img", "").replace(".png", ""))

    if number <= 885:
        classes.setdefault(row["grasp_name"], []).append(row)

cell_width = 180
cell_height = 165

preview = Image.new("RGB", (cell_width * 4, cell_height * 5), "white")
draw = ImageDraw.Draw(preview)

for row_index, (class_name, samples) in enumerate(sorted(classes.items())):
    selected = random.sample(samples, min(4, len(samples)))

    for col_index, row in enumerate(selected):
        image_path = IMAGE_DIR / row["image_name"]

        with Image.open(image_path) as img:
            img = img.convert("L")
            img.thumbnail((150, 120))
            img = img.convert("RGB")

        x = col_index * cell_width
        y = row_index * cell_height

        preview.paste(img, (x + 10, y + 5))
        draw.text(
            (x + 10, y + 130),
            class_name,
            fill="black"
        )
        draw.text(
            (x + 10, y + 145),
            row["image_name"],
            fill="black"
        )

preview.save(OUTPUT)

print("Preview created:", OUTPUT)