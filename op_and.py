import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """見やすい等幅フォントを読み込み、見つからなければデフォルトフォントを使う。"""
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default(size=size)


def build_axis_labels(mode: str, asc: bool) -> tuple[list[str], list[str]]:
    """行（上位4bit）・列（下位4bit）の外周ラベル文字列を生成する。"""
    vals = list(range(16)) if asc else list(range(15, -1, -1))
    if mode == "bin":
        labels = [f"{v:04b}" for v in vals]
        return labels, labels
    if mode == "hex":
        labels = [f"{v:X}" for v in vals]
        return labels, labels
    if mode == "dec":
        row_labels = [str(v * 16) for v in vals]
        col_labels = [f"+{v}" for v in vals]
        return row_labels, col_labels
    raise ValueError(f"Unsupported label mode: {mode}")


def generate_and_mask_grid(
    input_path: Path,
    output_path: Path,
    tile_width: int = 256,
    gap: int = 25,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    asc: bool = False,
    label: str | None = None,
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

    # ラベル描画用の外周余白を計算（上下左右すべて同じ幅に揃える）
    outer_margin = gap
    row_labels: list[str] = []
    col_labels: list[str] = []
    font = None
    if label is not None:
        font_size = max(12, int(tile_width * 0.12))
        font = load_font(font_size)
        row_labels, col_labels = build_axis_labels(label, asc)
        max_row_w = max(font.getbbox(t)[2] - font.getbbox(t)[0] for t in row_labels)
        max_col_h = max(font.getbbox(t)[3] - font.getbbox(t)[1] for t in col_labels)
        outer_margin = max(max_row_w, max_col_h) + gap * 2

    # 16x16グリッド用のキャンバスを作成
    cols, rows = 16, 16
    canvas_w = cols * tile_width + (cols - 1) * gap + outer_margin * 2
    canvas_h = rows * tile_height + (rows - 1) * gap + outer_margin * 2
    canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)

    # マスク値の順序（デフォルト: 255→0、--asc時: 0→255）
    masks = range(256) if asc else range(255, -1, -1)

    for idx, mask in enumerate(masks):
        r, c = divmod(idx, cols)
        y = outer_margin + r * (tile_height + gap)
        x = outer_margin + c * (tile_width + gap)

        # RGB各チャンネルに対して8ビットAND演算を適用
        masked_arr = base_arr & np.uint8(mask)
        canvas[y : y + tile_height, x : x + tile_width] = masked_arr

    # 出力先ディレクトリがなければ作成
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 拡張子に応じて自動でフォーマットを決定して保存（.bmp, .png, .tif 等）
    out_img = Image.fromarray(canvas, mode="RGB")

    # 外周ラベルを描画
    if label is not None and font is not None:
        draw = ImageDraw.Draw(out_img)
        text_color = (0, 0, 0)
        for c, text in enumerate(col_labels):
            cx = outer_margin + c * (tile_width + gap) + tile_width / 2
            cy = outer_margin / 2
            draw.text((cx, cy), text, fill=text_color, font=font, anchor="mm")
        for r, text in enumerate(row_labels):
            lx = outer_margin / 2
            ly = outer_margin + r * (tile_height + gap) + tile_height / 2
            draw.text((lx, ly), text, fill=text_color, font=font, anchor="mm")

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
        default=None,
        help="出力画像パス (デフォルト: ./result/and_<入力ファイル名>.bmp)",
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
    parser.add_argument(
        "-l",
        "--label",
        choices=["bin", "hex", "dec"],
        default=None,
        help="外周（左・上）に付けるマスク値ラベルの表記 (bin / hex / dec)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_path = args.output or Path("result") / f"and_{args.input.stem}.bmp"
    generate_and_mask_grid(
        input_path=args.input,
        output_path=output_path,
        tile_width=args.tile_width,
        gap=args.gap,
        asc=args.asc,
        label=args.label,
    )