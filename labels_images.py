
import os
import csv
import cv2

# Dataset image folder
image_folder = os.path.join(
    "cncr_object_grasp_dataset-master",
    "objects"
)

# Output CSV file
csv_file = "labels.csv"

classes = {
    1: "Large Diameter",
    2: "Palmar Pinch",
    3: "Precision Sphere",
    4: "Precision Disk",
    5: "Parallel Extension"
}

if not os.path.isdir(image_folder):
    print("Image folder not found!")
    raise SystemExit

# Read existing labels so progress is not lost
labels = {}

if os.path.exists(csv_file):
    with open(csv_file, "r", newline="") as f:
        for row in csv.DictReader(f):
            labels[row["image_name"]] = (
                row["class_id"], row["grasp_name"]
            )

images = sorted(
    [f for f in os.listdir(image_folder)
     if f.lower().endswith((".png", ".jpg", ".jpeg"))],
    key=lambda name: int(
        os.path.splitext(name)[0].replace("img", "")
    ) if os.path.splitext(name)[0].replace("img", "").isdigit()
    else 0
)

print("Total images:", len(images))
print("Already labelled:", len(labels))
print("\nPress 1-5 to assign a class.")
print("Press S to skip; Q to save and quit.")

for name in images:
    if name in labels:
        continue

    path = os.path.join(image_folder, name)
    image = cv2.imread(path)

    if image is None:
        continue

    image = cv2.resize(image, (400, 400))

    cv2.putText(
        image, name, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (255, 255, 255), 2
    )

    cv2.imshow("Grasp Image - Select Class", image)

    print("\nImage:", name)
    print("1 Large Diameter | 2 Palmar Pinch")
    print("3 Precision Sphere | 4 Precision Disk")
    print("5 Parallel Extension")

    key = cv2.waitKey(0) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("s"):
        continue

    elif key in [ord(str(i)) for i in range(1, 6)]:
        class_id = int(chr(key))
        labels[name] = (
            str(class_id - 1),
            classes[class_id]
        )

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["image_name", "class_id", "grasp_name"]
            )

            for img, (cid, cname) in labels.items():
                writer.writerow([img, cid, cname])

        print("Saved:", name, "->", classes[class_id])

cv2.destroyAllWindows()

print("\nLabelling session finished.")
print("Labels saved in:", csv_file)
print("Total labelled:", len(labels))
