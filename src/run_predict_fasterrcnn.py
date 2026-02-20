import argparse
from models.fasterrcnn.predict import fasterrcnn_predict
from paths import PATH_FASTER_RCNN_MODEL, PATH_TEST_MERGED


def main():
    parser = argparse.ArgumentParser(description="Run Faster-RCNN prediction on test images")
    parser.add_argument("--input", "-i", default=PATH_TEST_MERGED,
                        help="Path to image or directory (default: test/merged)")
    parser.add_argument("--model", "-m", default=PATH_FASTER_RCNN_MODEL,
                        help="Path to model weights")
    parser.add_argument("--device", "-d", default=None,
                        help="Device: 'cuda' or 'cpu' (default: auto-detect)")
    parser.add_argument("--debug", action="store_true",
                        help="Save annotated debug images")
    args = parser.parse_args()

    result = fasterrcnn_predict(
        args.input, model_path=args.model,
        device=args.device, save_debug=args.debug,
    )
    print(f"Average inference time: {result.time_ms:.2f} ms")


if __name__ == "__main__":
    main()
