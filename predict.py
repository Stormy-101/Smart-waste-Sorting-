
from ultralytics import YOLO
import torch


def main():
    print("SMART WASTE SORTER")
    print("-" * 40)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Load a small pretrained YOLO model.
    model = YOLO("yolo11n.pt")

    print("\nModel loaded successfully!")
    print("Model classes:", len(model.names))

    print("\nAvailable pretrained classes:")
    for class_id, class_name in model.names.items():
        print(f"{class_id}: {class_name}")


if __name__ == "__main__":
    main()
