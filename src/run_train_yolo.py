import argparse
from models.yolo.train import yolo_train_and_save_model
from paths import YOLO_BASE_MODELS, YOLO_CUSTOM_MODELS


def main():
    parser = argparse.ArgumentParser(description="Train YOLO model on relay logo dataset")
    parser.add_argument("--variant", "-v", choices=["n", "s", "m"], default="n",
                        help="YOLO model variant: n=nano, s=small, m=medium (default: n)")
    parser.add_argument("--epochs", "-e", type=int, default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size (default: 640)")
    parser.add_argument("--batch", "-b", type=int, default=1,
                        help="Batch size (default: 1)")
    parser.add_argument("--device", "-d", default=None,
                        help="Device: 'cuda' or 'cpu' (default: auto-detect)")
    parser.add_argument("--workers", "-w", type=int, default=0,
                        help="DataLoader workers (default: 0)")
    args = parser.parse_args()

    base_model = YOLO_BASE_MODELS[args.variant]
    custom_model = YOLO_CUSTOM_MODELS[args.variant]

    print(f"Training YOLO {args.variant.upper()} for {args.epochs} epochs")
    yolo_train_and_save_model(
        base_model, custom_model,
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers,
    )


if __name__ == "__main__":
    main()
