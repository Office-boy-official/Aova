"""
Aim: Implementing a computer vision project, such as object detection or image segmentation.
"""

from pathlib import Path
import cv2
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "yolov8n.pt"
    image_path = base_dir / "sample.jpg"
    output_path = base_dir / "output_detected.jpg"

    model = YOLO(str(model_path))
    results = model(str(image_path))

    annotated_image = results[0].plot()
    cv2.imwrite(str(output_path), annotated_image)
    print(f"Saved annotated output to: {output_path}")

    resized_image = cv2.resize(annotated_image, (800, 800))
    cv2.namedWindow("Processed Image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Processed Image", resized_image.shape[1], resized_image.shape[0])
    cv2.imshow("Processed Image", resized_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
