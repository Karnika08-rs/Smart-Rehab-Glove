from pathlib import Path
from PIL import Image
import numpy as np

BASE = Path(__file__).resolve().parent
RAW = BASE / "rawImages"
OBJECTS = BASE / "objects"

matches = sorted(
    set(p.name for p in RAW.glob("*.png")) &
    set(p.name for p in OBJECTS.glob("*.png"))
)

print("Matching images:", len(matches))

for name in matches[:10]:
    raw_img = np.array(Image.open(RAW / name).convert("L"))
    obj_img = np.array(Image.open(OBJECTS / name).convert("L"))

    print(
        name,
        "| Raw:", raw_img.shape,
        "| Object:", obj_img.shape,
        "| Identical:", np.array_equal(raw_img, obj_img)
    )