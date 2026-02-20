import argparse
from models.yolo.predict import yolo_predict
from paths import YOLO_CUSTOM_MODELS, PATH_TEST_MERGED


def main():
    parser = argparse.ArgumentParser(description="Run YOLO prediction on test images")
    parser.add_argument("--variant", "-v", choices=["n", "s", "m"], default="n",
                        help="YOLO model variant: n=nano, s=small, m=medium (default: n)")
    parser.add_argument("--input", "-i", default=PATH_TEST_MERGED,
                        help="Path to image or directory (default: test/merged)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Confidence threshold (default: 0.5)")
    parser.add_argument("--device", "-d", default=None,
                        help="Device: 'cuda' or 'cpu' (default: auto-detect)")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save annotated result images")
    args = parser.parse_args()

    model_path = YOLO_CUSTOM_MODELS[args.variant]
    result = yolo_predict(
        args.input, model_path,
        conf=args.conf, device=args.device, save=not args.no_save,
    )
    print(f"Average inference time: {result.time_ms:.2f} ms")


if __name__ == "__main__":
    main()
