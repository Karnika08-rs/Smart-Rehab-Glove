
import os
import cv2

input_folder = "cncr_object_grasp_dataset-master/objects"
output_folder = "processed_images"

os.makedirs(output_folder, exist_ok=True)

count = 0

for filename in os.listdir(input_folder):

    if filename.lower().endswith(".png"):

        image_path = os.path.join(input_folder, filename)
        image = cv2.imread(image_path)

        if image is not None:

            # Resize image to 40 x 40
            resized = cv2.resize(image, (40, 40))

            # Save processed image
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, resized)

            count += 1

print("Preprocessing completed!")
print("Images processed:", count)
print("Image size: 40 x 40")
