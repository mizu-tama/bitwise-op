import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

CHANNEL_INDEX = {"r": 0, "g": 1, "b": 2}


def parse_color(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.lstrip("#")
    if len(s) != 6:
        raise argparse.ArgumentTypeError(f"色は #RRGGBB 形式で指定してください: {hex_color}")
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"不正なカラーコードです: {hex_color}") from e


def parse_channels(text: str) -> str:
    """'r', 'gb', 'RGB' などを正規化して 'rgb' 順の重複なし文字列にする。"""
    s = text.lower()
    if not s or any(ch not in CHANNEL_INDEX for ch in s):
        raise argparse.ArgumentTypeError(
            f"チャンネルは r, g, b の組み合わせで指定してください: {text}"
        )
    return "".join(ch for ch in "rgb" if ch in s)


def apply_channel_not(arr: np.ndarray, channels: str) -> np.ndarray:
    """指定したチャンネルのみ8ビットNOT演算を適用する。"""
    out = arr.copy()
    for ch in channels:
        idx = CHANNEL_INDEX[ch]
        out[:, :, idx] = ~out[:, :, idx]
    return out


def invert_single(input_path: Path, output_path: Path, channels: str) -> None:
    with Image.open(input_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)

    inverted_arr = apply_channel_not(arr, channels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = Image.fromarray(inverted_arr, mode="RGB")
    out_img.save(output_path)
    print(f"Saved: {output_path} ({out_img.width}x{out_img.height} px, channels={channels.upper()})")


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def generate_channel_grid(
    input_path: Path,
    output_path: Path,
    tile_width: int = 512,
    cols: int = 4,
    gap: int = 24,
    border: int = 1,
    border_color: tuple[int, int, int] = (0, 0, 0),
    bg_color: tuple[int, int, int] = (255, 255, 255),
    show_label: bool = False,
) -> None:
    """R・G・BそれぞれのNOT適用/非適用（全8通り）をグリッド画像として出力する。"""
    with Image.open(input_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        aspect_ratio = img.height / img.width
        tile_height = max(1, int(round(tile_width * aspect_ratio)))
        base_img = img.resize((tile_width, tile_height), Image.Resampling.LANCZOS)

    base_arr = np.asarray(base_img, dtype=np.uint8)

    # 3bit (R, G, B) の 000 〜 111
    patterns = [
        ("000", ""),
        ("001", "b"),
        ("010", "g"),
        ("011", "gb"),
        ("100", "r"),
        ("101", "rb"),
        ("110", "rg"),
        ("111", "rgb"),
    ]

    rows = (len(patterns) + cols - 1) // cols
    framed_w = tile_width + border * 2
    framed_h = tile_height + border * 2

    font_size = max(12, int(tile_width * 0.045))
    font = load_font(font_size) if show_label else None
    label_h = int(font_size * 1.6) if show_label else 0
    cell_h = framed_h + label_h

    canvas_w = cols * framed_w + (cols - 1) * gap + gap * 2
    canvas_h = rows * cell_h + (rows - 1) * gap + gap * 2
    canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)

    for idx, (_, channels) in enumerate(patterns):
        r, c = divmod(idx, cols)
        y = gap + r * (cell_h + gap)
        x = gap + c * (framed_w + gap)

        if border > 0:
            canvas[y : y + framed_h, x : x + framed_w] = border_color

        tile_arr = apply_channel_not(base_arr, channels)
        canvas[
            y + border : y + border + tile_height,
            x + border : x + border + tile_width,
        ] = tile_arr

    out_img = Image.fromarray(canvas, mode="RGB")

    if show_label and font is not None:
        draw = ImageDraw.Draw(out_img)
        text_color = (0, 0, 0) if sum(bg_color) > 382 else (255, 255, 255)
        for idx, (bits, channels) in enumerate(patterns):
            r, c = divmod(idx, cols)
            y = gap + r * (cell_h + gap) + framed_h + int(font_size * 0.35)
            x = gap + c * (framed_w + gap)
            ch_label = channels.upper() if channels else "NONE"
            draw.text((x, y), f"{bits}  ({ch_label})", fill=text_color, font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(output_path)
    print(f"Saved: {output_path} ({canvas_w}x{canvas_h} px)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply 8-bit bitwise NOT (all channels, specific channels, or 8-pattern grid)."
    )
    parser.add_argument("input", type=Path, help="入力画像パス (JPEG等)")
    parser.add_argument(
        "-c",
        "--channels",
        type=parse_channels,
        default="rgb",
        help="反転するチャンネル (r, g, b の組み合わせ。デフォルト: rgb)",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="R/G/BのNOT有無の全8パターンをグリッド画像として出力する",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=4,
        choices=[2, 4, 8],
        help="グリッドの列数 (2=2x4, 4=4x2, 8=横1列。デフォルト: 4)",
    )
    parser.add_argument(
        "-w",
        "--tile-width",
        type=int,
        default=512,
        help="グリッド時の1タイル幅(px) (デフォルト: 512)",
    )
    parser.add_argument(
        "-g",
        "--gap",
        type=int,
        default=24,
        help="グリッド時の余白(px) (デフォルト: 24)",
    )
    parser.add_argument(
        "-b",
        "--border",
        type=int,
        default=1,
        help="グリッド時の枠線の太さ(px)。0で枠なし (デフォルト: 1)",
    )
    parser.add_argument(
        "--border-color",
        type=parse_color,
        default="#000000",
        help="枠線の色 #RRGGBB (デフォルト: #000000)",
    )
    parser.add_argument(
        "--bg-color",
        type=parse_color,
        default="#ffffff",
        help="背景色 #RRGGBB (デフォルト: #ffffff)",
    )
    parser.add_argument(
        "--label",
        action="store_true",
        help="グリッド時に各タイルの下に '100 (R)' のようなラベルを表示する",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="出力画像パス (未指定時は result/ 以下に自動命名)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.grid:
        output_path = args.output or Path("result") / f"not_grid_{args.input.stem}.bmp"
        generate_channel_grid(
            input_path=args.input,
            output_path=output_path,
            tile_width=args.tile_width,
            cols=args.cols,
            gap=args.gap,
            border=args.border,
            border_color=args.border_color,
            bg_color=args.bg_color,
            show_label=args.label,
        )
    else:
        suffix = "" if args.channels == "rgb" else f"_{args.channels}"
        output_path = args.output or Path("result") / f"not{suffix}_{args.input.stem}.bmp"
        invert_single(
            input_path=args.input,
            output_path=output_path,
            channels=args.channels,
        )