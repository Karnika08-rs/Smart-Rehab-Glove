import os

folder = os.path.join(
    "cncr_object_grasp_dataset-master",
    "objects"
)

images = [
    f for f in os.listdir(folder)
    if f.lower().endswith(".png")
]

print("Total images:", len(images))
print("\nFirst 30 image names:")

for image in sorted(images)[:30]:
    print(image)