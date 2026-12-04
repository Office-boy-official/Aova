from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

results = model("1.jpg")

image = results[0].plot()

for box in results[0].boxes:
    print(model.names[int(box.cls)], round(float(box.conf), 2))

resized_image = cv2.resize(image, (800, 800))
cv2.namedWindow("Processed Image", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Processed Image", 800, 800)
cv2.imshow("Processed Image", resized_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
