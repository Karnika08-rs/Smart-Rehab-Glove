
import cv2
from ultralytics import YOLO

# Load YOLOv8n
model = YOLO("yolov8n.pt")

# Fixed serial numbers
TARGET_OBJECTS = {
    "cell phone": "A",
    "bottle": "B",
    "scissors": "C"
}

# Remember detected objects
remembered = set()

cap = cv2.VideoCapture(0)

print("Detecting cell phone, bottle and scissors...")
print("Press Q to exit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.35, verbose=False)

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            object_name = model.names[class_id]

            # Ignore every object except the three selected
            if object_name not in TARGET_OBJECTS:
                continue

            serial = TARGET_OBJECTS[object_name]

            # Remember the object category
            remembered.add(object_name)

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = f"Serial Number: {serial} - {object_name}"

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

    # Display memory
    y = 30

    cv2.putText(
        frame, "OBJECT MEMORY",
        (10, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 0), 2
    )

    for name, serial in TARGET_OBJECTS.items():
        y += 30

        status = "DETECTED" if name in remembered else "NOT DETECTED"

        cv2.putText(
            frame,
            f"{serial}: {name} - {status}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0) if name in remembered else (0, 0, 255),
            2
        )

    cv2.imshow("Smart Rehab Glove - Object Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
