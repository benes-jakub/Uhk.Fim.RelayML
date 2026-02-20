import os
import argparse
import shutil
import random


def split_dataset(image_dir, label_dir, val_count=100, extension=".bmp", seed=None):
    """Split a YOLO dataset into train/val by moving files.

    Args:
        image_dir: Directory containing images (train split).
        label_dir: Directory containing YOLO .txt labels (train split).
        val_count: Number of images to move to validation set.
        extension: Image file extension.
        seed: Random seed for reproducibility.
    """
    if seed is not None:
        random.seed(seed)

    image_files = [f for f in os.listdir(image_dir) if f.endswith(extension)]

    if len(image_files) < val_count:
        raise ValueError(
            f"Only {len(image_files)} images found in {image_dir}, "
            f"need at least {val_count} for validation split"
        )

    val_image_dir = os.path.join(os.path.dirname(image_dir), "images", "val")
    val_label_dir = os.path.join(os.path.dirname(label_dir), "labels", "val")
    os.makedirs(val_image_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    selected = random.sample(image_files, val_count)

    moved = 0
    for image in selected:
        base_name = os.path.splitext(image)[0]
        txt_file = base_name + ".txt"

        image_path = os.path.join(image_dir, image)
        txt_path = os.path.join(label_dir, txt_file)

        if os.path.exists(txt_path):
            shutil.move(image_path, os.path.join(val_image_dir, image))
            shutil.move(txt_path, os.path.join(val_label_dir, txt_file))
            moved += 1
        else:
            print(f"Warning: no label file for {image}, skipping")

    print(f"Moved {moved} images to validation set")


def main():
    parser = argparse.ArgumentParser(description="Split YOLO dataset into train/val")
    parser.add_argument("--image-dir", "-i", required=True, help="Directory with training images")
    parser.add_argument("--label-dir", "-l", required=True, help="Directory with YOLO label files")
    parser.add_argument("--val-count", "-n", type=int, default=100,
                        help="Number of images for validation (default: 100)")
    parser.add_argument("--ext", default=".bmp", help="Image extension (default: .bmp)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args = parser.parse_args()

    split_dataset(args.image_dir, args.label_dir, val_count=args.val_count,
                  extension=args.ext, seed=args.seed)


if __name__ == "__main__":
    main()
