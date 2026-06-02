import argparse
import json
from pathlib import Path
from model import predict_image


def main():
    parser = argparse.ArgumentParser(description="Run predict_image() on a local image file")
    parser.add_argument("image", help="Path to an image file to classify")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Image not found: {img_path}")
        return

    with img_path.open("rb") as f:
        data = f.read()

    result = predict_image(data)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
