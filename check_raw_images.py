
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW_DIR = BASE / "rawImages"

expected = set(range(1, 886))

actual = {
    int(p.stem.replace("img", ""))
    for p in RAW_DIR.glob("img*.png")
    if p.stem.replace("img", "").isdigit()
}

missing = sorted(expected - actual)
extra = sorted(actual - expected)

print("Expected images:", len(expected))
print("Available numbered images:", len(actual))
print("Missing images:", len(missing))
print("Extra images:", len(extra))

print("\nFirst 30 missing image numbers:")
print(missing[:30])

print("\nFirst 20 available image numbers:")
print(sorted(actual)[:20])
