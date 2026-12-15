
import cv2
import serial
import time
from ultralytics import YOLO

# Load YOLOv8n model
model = YOLO("yolov8n.pt")

# Connect ESP32
# Change COM6 if your ESP32 uses another port
esp32 = serial.Serial("COM6", 115200, timeout=1)

time.sleep(2)

# Fixed object serial numbers
TARGET_OBJECTS = {
    "cell phone": "A",
    "bottle": "B",
    "scissors": "C"
}

last_command = None
missing_frames = 0

# Start laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Laptop camera not found!")
    esp32.close()
    exit()

print("Smart Rehab Glove Started")
print("Cell phone = A")
print("Bottle = B")
print("Scissors = C")
print("Press Q to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.45, verbose=False)

    detected_objects = []

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            object_name = model.names[class_id]

            if object_name not in TARGET_OBJECTS:
                continue

            command = TARGET_OBJECTS[object_name]
            confidence = float(box.conf[0])

            detected_objects.append(
                (confidence, object_name, command)
            )

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = f"Serial: {command} - {object_name}"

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

    if detected_objects:

        missing_frames = 0

        best = max(detected_objects, key=lambda item: item[0])

        confidence, object_name, command = best

        if command != last_command:

            esp32.write(command.encode())
            esp32.flush()

            print("Detected:", object_name)
            print("Serial Number:", command)
            print("Command sent to ESP32")

            last_command = command

    else:

        missing_frames += 1

        if missing_frames >= 15:
            last_command = None

    cv2.imshow("Smart Rehab Glove", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
esp32.close()
cv2.destroyAllWindows()
