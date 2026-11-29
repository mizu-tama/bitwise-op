import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def invert_image(input_path: Path, output_path: Path) -> None:
    """入力画像のRGB各チャンネルに8ビットNOT演算を適用して保存する。"""
    with Image.open(input_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)

    inverted_arr = ~arr

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = Image.fromarray(inverted_arr, mode="RGB")
    out_img.save(output_path)
    print(f"Saved: {output_path} ({out_img.width}x{out_img.height} px)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply 8-bit bitwise NOT (negative inversion) to an image."
    )
    parser.add_argument("input", type=Path, help="入力画像パス (JPEG等)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="出力画像パス (デフォルト: result/not_<入力名>.bmp)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_path = args.output or Path("result") / f"not_{args.input.stem}.bmp"
    invert_image(input_path=args.input, output_path=output_path)