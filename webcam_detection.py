
import cv2
from ultralytics import YOLO

# Load YOLOv8 pretrained model
print("Loading YOLOv8 model...")

model = YOLO("yolov8n.pt")

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not detected!")
    exit()

print("Webcam started successfully!")
print("Press Q to exit.")

while True:

    # Capture image from webcam
    ret, frame = cap.read()

    if not ret:
        print("Unable to read webcam frame")
        break

    # Detect objects
    results = model.predict(frame, conf=0.5, verbose=False)

    # Draw detection boxes
    for result in results:

        for box in result.boxes:

            # Get coordinates
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Calculate width and height
            width = x2 - x1
            height = y2 - y1

            # Get object name
            class_id = int(box.cls[0])
            label = model.names[class_id]

            # Print object information
            print(
                "Object:", label,
                "| Width:", round(width, 2), "pixels",
                "| Height:", round(height, 2), "pixels"
            )

        # Display bounding boxes
        frame = result.plot()

    # Show webcam window
    cv2.imshow("Smart Rehab Glove - YOLO Detection", frame)

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release webcam
cap.release()

# Close windows
cv2.destroyAllWindows()

print("Program stopped successfully!")
