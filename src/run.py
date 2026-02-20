import argparse
import time
import sys

from paths import (
    YOLO_BASE_MODELS, YOLO_CUSTOM_MODELS,
    PATH_YOLO_MODEL_CUSTOM_N, PATH_YOLO_MODEL_V11_N,
    PATH_TEST_MERGED, PATH_TEST_PE514F03, PATH_TEST_PE514024, PATH_TEST_PE014012,
)


def cmd_train(args):
    """Train a detection model."""
    if args.model == "yolo":
        from models.yolo.train import yolo_train_and_save_model
        base_path = YOLO_BASE_MODELS[args.variant]
        custom_path = YOLO_CUSTOM_MODELS[args.variant]
        print(f"Training YOLO {args.variant.upper()} | epochs={args.epochs} "
              f"imgsz={args.imgsz} batch={args.batch}")
        yolo_train_and_save_model(
            base_path, custom_path,
            epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device,
        )
    elif args.model == "fasterrcnn":
        from models.fasterrcnn.train import fasterrcnn_train_and_save_model
        print(f"Training Faster-RCNN | epochs={args.epochs} lr={args.lr} batch={args.batch}")
        fasterrcnn_train_and_save_model(
            epochs=args.epochs, batch_size=args.batch,
            lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay,
            device=args.device,
        )


def cmd_predict(args):
    """Run prediction on test images."""
    if args.model == "yolo":
        from models.yolo.predict import yolo_predict
        model_path = YOLO_CUSTOM_MODELS[args.variant]
        result = yolo_predict(
            args.input, model_path,
            conf=args.conf, device=args.device, save=not args.no_save,
        )
        print(f"YOLO {args.variant.upper()} avg inference: {result.time_ms:.2f} ms")
    elif args.model == "fasterrcnn":
        from models.fasterrcnn.predict import fasterrcnn_predict
        result = fasterrcnn_predict(
            args.input, device=args.device, save_debug=args.debug,
        )
        print(f"Faster-RCNN avg inference: {result.time_ms:.2f} ms")


def cmd_pipeline(args):
    """Run the full pipeline: detection + OCR."""
    from models.fasterrcnn.get_boxes import load_model_fasterrcnn, find_boxes_fasterrcnn
    from models.yolo.predict import yolo_predict
    from ocr.ocr import execute_ocr, OCRType

    ocr_map = {"tesseract": OCRType.TESSERACT, "easyocr": OCRType.EASY_OCR, "keras": OCRType.KERAS_OCR}
    ocr_type = ocr_map[args.ocr]

    # Detection
    t0 = time.time()
    if args.model == "fasterrcnn":
        model, device = load_model_fasterrcnn(device=args.device)
        t_load = time.time() - t0
        t1 = time.time()
        boxes = find_boxes_fasterrcnn(args.input, model, device)
        t_detect = time.time() - t1
    else:
        t_load = 0
        t1 = time.time()
        result = yolo_predict(
            args.input, YOLO_CUSTOM_MODELS[args.variant],
            conf=args.conf, device=args.device, save=False, verbose=False,
        )
        boxes = result.detected_boxes
        t_detect = time.time() - t1

    # OCR
    t2 = time.time()
    ocr_result = execute_ocr(
        dataset_path=args.input,
        text_to_find=args.text,
        crop_regions=boxes,
        preprocessing=args.preprocessing,
        ocr_type=ocr_type,
        debug=args.debug,
    )
    t_ocr = time.time() - t2

    print(f"\n--- Pipeline Results ---")
    print(f"Model load time: {t_load:.3f}s")
    print(f"Detection time:  {t_detect:.3f}s")
    print(f"OCR time:        {t_ocr:.3f}s")
    print(f"Total:           {t_load + t_detect + t_ocr:.3f}s")
    print(f"OCR reliability: {ocr_result['reliability']:.4f} "
          f"({ocr_result['positive']}/{ocr_result['total']})")


def main():
    parser = argparse.ArgumentParser(
        description="Uhk.Fim.RelayML — Relay label quality control with neural networks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python run.py train --model yolo --variant n --epochs 20
  python run.py train --model fasterrcnn --epochs 15 --lr 0.001
  python run.py predict --model yolo --variant m --input ../dataset/test/merged/
  python run.py pipeline --model yolo --text PE514F03 --ocr tesseract
""",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- train ---
    p_train = subparsers.add_parser("train", help="Train a detection model")
    p_train.add_argument("--model", choices=["yolo", "fasterrcnn"], default="yolo",
                         help="Detection model (default: yolo)")
    p_train.add_argument("--variant", "-v", choices=["n", "s", "m"], default="n",
                         help="YOLO variant: n/s/m (default: n)")
    p_train.add_argument("--epochs", "-e", type=int, default=10,
                         help="Training epochs (default: 10)")
    p_train.add_argument("--imgsz", type=int, default=640,
                         help="Image size for YOLO (default: 640)")
    p_train.add_argument("--batch", "-b", type=int, default=1,
                         help="Batch size (default: 1)")
    p_train.add_argument("--lr", type=float, default=0.005,
                         help="Learning rate for Faster-RCNN (default: 0.005)")
    p_train.add_argument("--momentum", type=float, default=0.9,
                         help="SGD momentum (default: 0.9)")
    p_train.add_argument("--weight-decay", type=float, default=0.0005,
                         help="SGD weight decay (default: 0.0005)")
    p_train.add_argument("--device", "-d", default=None,
                         help="Device: 'cuda' or 'cpu' (default: auto)")
    p_train.set_defaults(func=cmd_train)

    # --- predict ---
    p_pred = subparsers.add_parser("predict", help="Run prediction on images")
    p_pred.add_argument("--model", choices=["yolo", "fasterrcnn"], default="yolo",
                        help="Detection model (default: yolo)")
    p_pred.add_argument("--variant", "-v", choices=["n", "s", "m"], default="n",
                        help="YOLO variant (default: n)")
    p_pred.add_argument("--input", "-i", default=PATH_TEST_MERGED,
                        help="Image or directory path")
    p_pred.add_argument("--conf", type=float, default=0.5,
                        help="YOLO confidence threshold (default: 0.5)")
    p_pred.add_argument("--device", "-d", default=None,
                        help="Device (default: auto)")
    p_pred.add_argument("--no-save", action="store_true",
                        help="Don't save annotated images")
    p_pred.add_argument("--debug", action="store_true",
                        help="Save debug images (Faster-RCNN)")
    p_pred.set_defaults(func=cmd_predict)

    # --- pipeline ---
    p_pipe = subparsers.add_parser("pipeline", help="Full pipeline: detection + OCR")
    p_pipe.add_argument("--model", choices=["yolo", "fasterrcnn"], default="yolo",
                        help="Detection model (default: yolo)")
    p_pipe.add_argument("--variant", "-v", choices=["n", "s", "m"], default="n",
                        help="YOLO variant (default: n)")
    p_pipe.add_argument("--input", "-i", default=PATH_TEST_PE514F03,
                        help="Image or directory path")
    p_pipe.add_argument("--text", "-t", required=True,
                        help="Expected part number text (e.g. PE514F03)")
    p_pipe.add_argument("--ocr", choices=["tesseract", "easyocr", "keras"], default="tesseract",
                        help="OCR engine (default: tesseract)")
    p_pipe.add_argument("--preprocessing", "-p", default="none",
                        choices=["none", "binary", "mean", "gaus", "otsu",
                                 "erode", "dilate", "dilate_mean"],
                        help="Image preprocessing method (default: none)")
    p_pipe.add_argument("--conf", type=float, default=0.5,
                        help="YOLO confidence threshold (default: 0.5)")
    p_pipe.add_argument("--device", "-d", default=None,
                        help="Device (default: auto)")
    p_pipe.add_argument("--debug", action="store_true",
                        help="Save intermediate debug images")
    p_pipe.set_defaults(func=cmd_pipeline)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
