import cv2
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt

# Load the YOLO model
model = YOLO("C:/Users/adish/Downloads/Gauge detection.v1i.yolov11/runs/detect/train4/weights/best.pt")

# Load and run inference on the image
image_path = "test1.jpg"
results = model(image_path)

# Load image with OpenCV
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Loop through detections and draw bounding boxes
for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get bounding box coordinates
        confidence = box.conf[0].item()  # Confidence score
        class_id = int(box.cls[0].item())  # Class ID
        label = f"{model.names[class_id]}: {confidence:.2f}"
        
        # Draw rectangle and text
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Display the image
plt.figure(figsize=(10, 6))
plt.imshow(image)
plt.axis("off")
plt.show()
