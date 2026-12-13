
from ultralytics import YOLO
from pathlib import Path


def main():
    model = YOLO("yolo11n.pt")

    image_path = Path("datasets/test_images/waste.jpg")

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        print("Place a test image named waste.jpg in datasets/test_images/")
        return

    results = model.predict(
        source=str(image_path),
        conf=0.25,
        save=True
    )

    for result in results:
        print("\nDETECTION RESULTS")
        print("-" * 40)

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            print(
                f"Object: {class_name} | "
                f"Confidence: {confidence:.2%}"
            )

    print("\nDetection completed. Check the runs/detect folder.")


if __name__ == "__main__":
    main()
