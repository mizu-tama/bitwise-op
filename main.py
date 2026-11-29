import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def generate_and_mask_grid(
    input_path: Path,
    output_path: Path,
    tile_width: int = 256,
    gap: int = 25,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    asc: bool = False,
) -> None:
    """
    入力画像に対して 0〜255 のANDマスクを適用し、16x16のグリッド画像を生成する。
    """
    # 画像読み込み（EXIFの回転情報を反映し、RGBに統一）
    with Image.open(input_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")

        # 縦横比を維持して1タイル分のサイズにリサイズ
        aspect_ratio = img.height / img.width
        tile_height = max(1, int(round(tile_width * aspect_ratio)))
        base_img = img.resize((tile_width, tile_height), Image.Resampling.LANCZOS)

    base_arr = np.asarray(base_img, dtype=np.uint8)

    # 16x16グリッド用のキャンバスを作成
    cols, rows = 16, 16
    canvas_w = cols * tile_width + (cols + 1) * gap
    canvas_h = rows * tile_height + (rows + 1) * gap
    canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)

    # マスク値の順序（デフォルト: 255→0、--asc時: 0→255）
    masks = range(256) if asc else range(255, -1, -1)

    for idx, mask in enumerate(masks):
        r, c = divmod(idx, cols)
        y = gap + r * (tile_height + gap)
        x = gap + c * (tile_width + gap)

        # RGB各チャンネルに対して8ビットAND演算を適用
        masked_arr = base_arr & np.uint8(mask)
        canvas[y : y + tile_height, x : x + tile_width] = masked_arr

    # 出力先ディレクトリがなければ作成
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 拡張子に応じて自動でフォーマットを決定して保存（.bmp, .png, .tif 等）
    out_img = Image.fromarray(canvas, mode="RGB")
    out_img.save(output_path)
    print(f"Saved: {output_path} ({canvas_w}x{canvas_h} px)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply all 256 8-bit AND masks to an image and arrange them in a 16x16 grid."
    )
    parser.add_argument("input", type=Path, help="入力画像パス (JPEG等)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output.bmp"),
        help="出力画像パス (デフォルト: output.bmp)",
    )
    parser.add_argument(
        "-w",
        "--tile-width",
        type=int,
        default=256,
        help="1タイルあたりの幅(px)。元のまま並べるとファイルが巨大になるため調整用 (デフォルト: 256)",
    )
    parser.add_argument(
        "-g",
        "--gap",
        type=int,
        default=25,
        help="タイル間の余白(px) (デフォルト: 25)",
    )
    parser.add_argument(
        "--asc",
        action="store_true",
        help="0 (00000000) から 255 (11111111) の昇順で並べる",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_and_mask_grid(
        input_path=args.input,
        output_path=args.output,
        tile_width=args.tile_width,
        gap=args.gap,
        asc=args.asc,
    )