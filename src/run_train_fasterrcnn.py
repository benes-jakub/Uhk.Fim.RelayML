import argparse
from models.fasterrcnn.train import fasterrcnn_train_and_save_model


def main():
    parser = argparse.ArgumentParser(description="Train Faster-RCNN model on relay logo dataset")
    parser.add_argument("--epochs", "-e", type=int, default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--batch", "-b", type=int, default=1,
                        help="Batch size (default: 1)")
    parser.add_argument("--lr", type=float, default=0.005,
                        help="Learning rate (default: 0.005)")
    parser.add_argument("--momentum", type=float, default=0.9,
                        help="SGD momentum (default: 0.9)")
    parser.add_argument("--weight-decay", type=float, default=0.0005,
                        help="SGD weight decay (default: 0.0005)")
    parser.add_argument("--device", "-d", default=None,
                        help="Device: 'cuda' or 'cpu' (default: auto-detect)")
    args = parser.parse_args()

    print(f"Training Faster-RCNN for {args.epochs} epochs (lr={args.lr})")
    fasterrcnn_train_and_save_model(
        epochs=args.epochs, batch_size=args.batch,
        lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay,
        device=args.device,
    )


if __name__ == "__main__":
    main()
