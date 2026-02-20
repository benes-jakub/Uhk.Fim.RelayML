import os
import argparse
import xml.etree.ElementTree as ET


def convert_voc_to_yolo(voc_dir, yolo_output_dir, class_name='logo'):
    """Convert VOC XML annotation files to YOLO format .txt files.

    Args:
        voc_dir: Directory containing VOC XML annotation files.
        yolo_output_dir: Output directory for YOLO .txt label files.
        class_name: Class name to extract (others are ignored).
    """
    os.makedirs(yolo_output_dir, exist_ok=True)

    xml_files = [f for f in os.listdir(voc_dir) if f.endswith(".xml")]
    if not xml_files:
        print(f"No XML files found in {voc_dir}")
        return

    for file in xml_files:
        voc_file = os.path.join(voc_dir, file)
        tree = ET.parse(voc_file)
        root = tree.getroot()

        width = int(root.find('size/width').text)
        height = int(root.find('size/height').text)

        yolo_labels = []

        for obj in root.findall('object'):
            name = obj.find('name').text
            if name != class_name:
                continue

            bndbox = obj.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)

            # YOLO format: class x_center y_center width height (normalized)
            x_center = (xmin + xmax) / 2 / width
            y_center = (ymin + ymax) / 2 / height
            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height

            yolo_labels.append(f"0 {x_center} {y_center} {box_width} {box_height}")

        output_filename = file.replace(".xml", ".txt")
        output_path = os.path.join(yolo_output_dir, output_filename)

        with open(output_path, 'w') as f:
            f.write("\n".join(yolo_labels))

    print(f"Converted {len(xml_files)} annotations to YOLO format in {yolo_output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert VOC XML annotations to YOLO format")
    parser.add_argument("--input", "-i", required=True, help="Directory with VOC XML files")
    parser.add_argument("--output", "-o", required=True, help="Output directory for YOLO .txt files")
    parser.add_argument("--class-name", default="logo", help="Object class name (default: logo)")
    args = parser.parse_args()

    convert_voc_to_yolo(args.input, args.output, class_name=args.class_name)


if __name__ == "__main__":
    main()
