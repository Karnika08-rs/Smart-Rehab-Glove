
import os
import cv2
from collections import Counter

folder = "cncr_object_grasp_dataset-master/objects"

sizes = Counter()
unreadable = 0

for name in os.listdir(folder):
    path = os.path.join(folder, name)

    image = cv2.imread(path)

    if image is not None:
        height, width = image.shape[:2]
        sizes[(width, height)] += 1
    else:
        unreadable += 1

print("IMAGE SIZE REPORT")
print("-----------------")

for size, count in sizes.items():
    print(size, ":", count, "images")

print("\nUnreadable images:", unreadable)
print("Total images checked:", sum(sizes.values()) + unreadable)
