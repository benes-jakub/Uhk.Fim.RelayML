import os
import argparse
import cv2
import numpy as np
from glob import glob
import imgaug.augmenters as iaa


def load_image(image_path):
    return cv2.imread(image_path)


def save_image(image, output_path):
    cv2.imwrite(output_path, image)


def augment_images(image, num_augments=None, max_ops=3):
    """Generate augmented versions of a single image.

    Args:
        image: Source image (numpy array).
        num_augments: Number of augmented images to produce (random 3-5 if None).
        max_ops: Maximum number of augmentation operations per image.

    Returns:
        List of augmented images.
    """
    if num_augments is None:
        num_augments = np.random.randint(3, 6)

    aug = iaa.Sequential([
        iaa.SomeOf((1, max_ops), [
            iaa.Affine(rotate=(-2, 2)),
            iaa.AdditiveGaussianNoise(scale=(0, 0.05 * 255)),
            iaa.MotionBlur(k=3),
            iaa.Multiply((0.8, 1.2)),
            iaa.LinearContrast((0.8, 1.2)),
            iaa.Crop(percent=(0, 0.05)),
        ], random_order=True)
    ])

    return [aug(image=image) for _ in range(num_augments)]


def process_images(input_dir, output_dir, extension=".bmp", num_augments=None):
    """Augment all images in input_dir and save to output_dir."""
    image_paths = glob(os.path.join(input_dir, f"*{extension}"))

    if not image_paths:
        print(f"No {extension} images found in {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    for image_path in image_paths:
        image = load_image(image_path)
        if image is None:
            print(f"Error loading image: {image_path}")
            continue

        augmented = augment_images(image, num_augments=num_augments)

        base_name = os.path.splitext(os.path.basename(image_path))[0]
        for j, aug_img in enumerate(augmented):
            out_path = os.path.join(output_dir, f"{base_name}_aug_{j}{extension}")
            save_image(aug_img, out_path)
            print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Augment images for training data expansion")
    parser.add_argument("--input", "-i", required=True, help="Input directory with images")
    parser.add_argument("--output", "-o", required=True, help="Output directory for augmented images")
    parser.add_argument("--ext", default=".bmp", help="Image file extension (default: .bmp)")
    parser.add_argument("--num-augments", "-n", type=int, default=None,
                        help="Number of augmented images per source (default: random 3-5)")
    args = parser.parse_args()

    process_images(args.input, args.output, extension=args.ext,
                   num_augments=args.num_augments)


if __name__ == "__main__":
    main()
