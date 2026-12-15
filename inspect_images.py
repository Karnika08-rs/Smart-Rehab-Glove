
import os
import cv2

folder = "cncr_object_grasp_dataset-master/objects"

files = sorted(os.listdir(folder))

print("Total images:", len(files))

for name in files[:10]:
    path = os.path.join(folder, name)
    image = cv2.imread(path)

    if image is not None:
        height, width = image.shape[:2]
        print(name, "Width:", width, "Height:", height)

print("\nDataset inspection completed!")
