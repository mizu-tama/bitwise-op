import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

CHANNEL_INDEX = {"r": 0, "g": 1, "b": 2}
SQRT3_2 = math.sqrt(3.0) / 2.0

# 用紙サイズ (mm): 横向き
PAPER_SIZES_MM = {
    "a4": (297.0, 210.0),
    "a3": (420.0, 297.0),
}

# 正八面体の展開図定義（三角格子の頂点座標 (i, j)）
# 格子点 (i, j) の3彩色 (i - j) % 3 が 0:R(X), 1:G(Y), 2:B(Z) に対応し、
# 隣接する面は必ず1チャンネルだけ反転する。
# 各要素: (bits, channels, orientation, (apex, base_left, base_right))
NET_FACES = [
    ("010", "g",   "up",   ((1, 0), (0, 1), (1, 1))),  # T7
    ("000", "",    "down", ((0, 2), (0, 1), (1, 1))),  # T1
    ("001", "b",   "up",   ((1, 1), (0, 2), (1, 2))),  # T2
    ("011", "gb",  "down", ((1, 2), (1, 1), (2, 1))),  # T3
    ("111", "rgb", "up",   ((2, 1), (1, 2), (2, 2))),  # T4
    ("110", "rg",  "down", ((2, 2), (2, 1), (3, 1))),  # T5
    ("100", "r",   "up",   ((3, 1), (2, 2), (3, 2))),  # T6
    ("101", "rb",  "down", ((1, 3), (1, 2), (2, 2))),  # T8
]

# のりしろを付ける辺: (面インデックス, 辺の2頂点, 接着相手のビット表記)
# 5組の対応辺それぞれに1つずつ、干渉しない向きへ配置
GLUE_TABS = [
    (0, ((1, 0), (0, 1)), "110"),  # T7(010) <-> T5(110)
    (3, ((1, 1), (2, 1)), "010"),  # T3(011) <-> T7(010)
    (1, ((0, 1), (0, 2)), "100"),  # T1(000) <-> T6(100)
    (2, ((0, 2), (1, 2)), "101"),  # T2(001) <-> T8(101)
    (6, ((2, 2), (3, 2)), "101"),  # T6(100) <-> T8(101)
]


def lattice_to_unit(i: int, j: int) -> tuple[float, float]:
    """三角格子座標 (i, j) を1辺=1の2D座標 (x, y) に変換する。"""
    return (i + 0.5 * j, j * SQRT3_2)


def canonical_edge(v1: tuple[int, int], v2: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (v1, v2) if v1 < v2 else (v2, v1)


def apply_channel_not(arr: np.ndarray, channels: str) -> np.ndarray:
    out = arr.copy()
    for ch in channels:
        idx = CHANNEL_INDEX[ch]
        out[:, :, idx] = ~out[:, :, idx]
    return out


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


def compute_crop_triangle(
    img_w: int, img_h: int, crop_x: float, crop_y: float, zoom: float
) -> tuple[float, float, float, float]:
    """元画像上の切り抜き正三角形（上向き）の (x0, y0, crop_s, crop_h) を返す。"""
    max_s = min(float(img_w), float(img_h) / SQRT3_2)
    crop_s = max_s / zoom
    crop_h = crop_s * SQRT3_2
    cx = crop_x * img_w
    cy = crop_y * img_h
    return (cx - crop_s / 2.0, cy - crop_h / 2.0, crop_s, crop_h)


def save_crop_preview(
    input_path: Path,
    output_path: Path,
    crop_x: float,
    crop_y: float,
    zoom: float,
) -> None:
    """元画像上に切り抜き正三角形のガイドを重ねたプレビュー画像を出力する。"""
    with Image.open(input_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGBA")

    w, h = img.size
    x0, y0, crop_s, crop_h = compute_crop_triangle(w, h, crop_x, crop_y, zoom)
    tri_pts = [
        (x0 + crop_s / 2.0, y0),           # 上頂点
        (x0, y0 + crop_h),                 # 左下
        (x0 + crop_s, y0 + crop_h),        # 右下
    ]

    # 三角形の外側を半透明の黒で暗くする
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 140))
    mask = Image.new("L", (w, h), 255)
    ImageDraw.Draw(mask).polygon(tri_pts, fill=0)
    overlay.putalpha(mask.point(lambda p: 140 if p > 0 else 0))

    composed = Image.alpha_composite(img, overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)
    line_w = max(2, int(round(min(w, h) * 0.004)))
    draw.polygon(tri_pts, outline=(255, 64, 64), width=line_w)

    # 中心クロスヘア
    cx, cy = crop_x * w, crop_y * h
    r = max(8, int(round(min(w, h) * 0.015)))
    draw.line([(cx - r, cy), (cx + r, cy)], fill=(255, 255, 255), width=max(1, line_w // 2))
    draw.line([(cx, cy - r), (cx, cy + r)], fill=(255, 255, 255), width=max(1, line_w // 2))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(output_path)
    print(f"Saved preview: {output_path} ({w}x{h} px, crop=({crop_x}, {crop_y}), zoom={zoom})")


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int],
    width: int,
    dash_px: float,
    gap_px: float,
) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_px)
        draw.line(
            [(p1[0] + ux * pos, p1[1] + uy * pos), (p1[0] + ux * end, p1[1] + uy * end)],
            fill=color,
            width=width,
        )
        pos += dash_px + gap_px


def compute_tab_polygon(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    tab_h: float,
) -> list[tuple[float, float]]:
    """辺 (p1, p2) の外側（p3と反対側）に45度テーパーののりしろ台形を作る。"""
    ex, ey = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(ex, ey)
    ux, uy = ex / length, ey / length

    # 外向き法線を選択
    nx, ny = -uy, ux
    if nx * (p3[0] - p1[0]) + ny * (p3[1] - p1[1]) > 0:
        nx, ny = -nx, -ny

    q1 = (p1[0] + nx * tab_h + ux * tab_h, p1[1] + ny * tab_h + uy * tab_h)
    q2 = (p2[0] + nx * tab_h - ux * tab_h, p2[1] + ny * tab_h - uy * tab_h)
    return [p1, q1, q2, p2]


def render_face_label(tile_img: Image.Image, bits: str, channels: str) -> Image.Image:
    """上向き正三角形の下辺中央付近に視認性の高い小ラベルを描画する。"""
    w, h = tile_img.size
    out = tile_img.copy()
    draw = ImageDraw.Draw(out)

    font_size = max(12, int(round(w * 0.042)))
    font = load_font(font_size)
    ch_text = channels.upper() if channels else "NONE"
    text = f"{bits} ({ch_text})"

    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x = max(6, int(round(font_size * 0.45)))
    pad_y = max(3, int(round(font_size * 0.25)))

    cx = w / 2.0
    cy = h - max(th * 1.4, h * 0.09)
    rect = [
        cx - tw / 2.0 - pad_x,
        cy - th / 2.0 - pad_y,
        cx + tw / 2.0 + pad_x,
        cy + th / 2.0 + pad_y,
    ]
    draw.rectangle(rect, fill=(255, 255, 255))
    draw.text((cx - tw / 2.0 - bbox[0], cy - th / 2.0 - bbox[1]), text, fill=(0, 0, 0), font=font)
    return out


def generate_octahedron_net(
    input_path: Path,
    output_path: Path,
    crop_x: float = 0.5,
    crop_y: float = 0.5,
    zoom: float = 1.0,
    edge_mm: float = 65.0,
    paper: str = "a4",
    dpi: int = 300,
    show_label: bool = False,
) -> None:
    """写真から正八面体（RGBチャンネル別NOT全8面）の展開図を生成する。"""
    px_per_mm = dpi / 25.4
    edge_px = edge_mm * px_per_mm
    tri_w = int(round(edge_px))
    tri_h = int(round(edge_px * SQRT3_2))
    tab_h_unit = 0.16  # 1辺に対するのりしろ幅の比率

    # 全頂点とのりしろを含めたユニット座標上のバウンディングボックスを計算
    all_pts_unit: list[tuple[float, float]] = []
    for _, _, _, verts in NET_FACES:
        for v in verts:
            all_pts_unit.append(lattice_to_unit(*v))

    tab_polys_unit: list[tuple[int, tuple[tuple[int, int], tuple[int, int]], str, list[tuple[float, float]]]] = []
    for face_idx, (ev1, ev2), target_bits in GLUE_TABS:
        verts = NET_FACES[face_idx][3]
        v3 = next(v for v in verts if v != ev1 and v != ev2)
        poly = compute_tab_polygon(
            lattice_to_unit(*ev1),
            lattice_to_unit(*ev2),
            lattice_to_unit(*v3),
            tab_h_unit,
        )
        tab_polys_unit.append((face_idx, (ev1, ev2), target_bits, poly))
        all_pts_unit.extend(poly)

    min_x = min(p[0] for p in all_pts_unit)
    max_x = max(p[0] for p in all_pts_unit)
    min_y = min(p[1] for p in all_pts_unit)
    max_y = max(p[1] for p in all_pts_unit)

    net_w_px = (max_x - min_x) * edge_px
    net_h_px = (max_y - min_y) * edge_px

    if paper == "auto":
        margin_px = int(round(12.0 * px_per_mm))
        canvas_w = int(math.ceil(net_w_px)) + margin_px * 2
        canvas_h = int(math.ceil(net_h_px)) + margin_px * 2
    else:
        pw_mm, ph_mm = PAPER_SIZES_MM[paper]
        canvas_w = int(round(pw_mm * px_per_mm))
        canvas_h = int(round(ph_mm * px_per_mm))
        if net_w_px > canvas_w or net_h_px > canvas_h:
            print(
                f"警告: 展開図 ({net_w_px / px_per_mm:.1f}x{net_h_px / px_per_mm:.1f} mm) が "
                f"{paper.upper()} ({pw_mm:.0f}x{ph_mm:.0f} mm) を超えています。"
                " --edge-mm を小さくするか --paper a3 / auto を指定してください。"
            )

    # キャンバス中央へ配置するためのオフセット
    ox = (canvas_w - net_w_px) / 2.0 - min_x * edge_px
    oy = (canvas_h - net_h_px) / 2.0 - min_y * edge_px

    def to_px(pt_unit: tuple[float, float]) -> tuple[float, float]:
        return (ox + pt_unit[0] * edge_px, oy + pt_unit[1] * edge_px)

    # 元画像から上向き正三角形の矩形領域をサンプリング
    with Image.open(input_path) as src:
        src = ImageOps.exif_transpose(src).convert("RGB")
        x0, y0, crop_s, crop_h = compute_crop_triangle(src.width, src.height, crop_x, crop_y, zoom)
        base_rect = src.transform(
            (tri_w, tri_h),
            Image.Transform.AFFINE,
            (crop_s / tri_w, 0.0, x0, 0.0, crop_h / tri_h, y0),
            resample=Image.Resampling.BICUBIC,
            fillcolor=(255, 255, 255),
        )
    base_arr = np.asarray(base_rect, dtype=np.uint8)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # 1. のりしろ（白地＋薄いガイド文字）を描画
    tab_font = load_font(max(10, int(round(edge_px * 0.032))))
    tab_edge_set: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for _, (ev1, ev2), target_bits, poly_unit in tab_polys_unit:
        tab_edge_set.add(canonical_edge(ev1, ev2))
        poly_px = [to_px(p) for p in poly_unit]
        draw.polygon(poly_px, fill=(246, 246, 246))

        # のりしろ中央に接着先ヒントを薄く印字
        tcx = sum(p[0] for p in poly_px) / 4.0
        tcy = sum(p[1] for p in poly_px) / 4.0
        hint = f"→{target_bits}"
        tb = draw.textbbox((0, 0), hint, font=tab_font)
        draw.text(
            (tcx - (tb[2] - tb[0]) / 2.0, tcy - (tb[3] - tb[1]) / 2.0),
            hint,
            fill=(150, 150, 150),
            font=tab_font,
        )

    # 2. 8枚の三角形画像を貼り付け（境界の隙間を防ぐためアンチエイリアスなしで正確にマスク）
    up_mask = Image.new("L", (tri_w, tri_h), 0)
    ImageDraw.Draw(up_mask).polygon([(tri_w / 2.0, 0), (0, tri_h), (tri_w, tri_h)], fill=255)
    down_mask = Image.new("L", (tri_w, tri_h), 0)
    ImageDraw.Draw(down_mask).polygon([(tri_w / 2.0, tri_h), (0, 0), (tri_w, 0)], fill=255)

    edge_counts: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    for bits, channels, orient, verts in NET_FACES:
        # 辺の使用回数を集計（2回＝内部折り線、1回＝外周）
        for a, b in ((verts[0], verts[1]), (verts[1], verts[2]), (verts[2], verts[0])):
            ce = canonical_edge(a, b)
            edge_counts[ce] = edge_counts.get(ce, 0) + 1

        tile_arr = apply_channel_not(base_arr, channels)
        tile_img = Image.fromarray(tile_arr, mode="RGB")
        if show_label:
            tile_img = render_face_label(tile_img, bits, channels)

        pts_px = [to_px(lattice_to_unit(*v)) for v in verts]
        bx = int(round(min(p[0] for p in pts_px)))
        by = int(round(min(p[1] for p in pts_px)))

        if orient == "up":
            canvas.paste(tile_img, (bx, by), mask=up_mask)
        else:
            # 下向き面は180度回転して貼り付け
            canvas.paste(tile_img.rotate(180), (bx, by), mask=down_mask)

    # 3. 切り取り線（実線）と折り線（破線）を描画
    line_w = max(1, int(round(0.25 * px_per_mm)))
    dash_px = 2.5 * px_per_mm
    gap_px = 1.8 * px_per_mm

    # のりしろ外周（切り取り実線）
    for _, _, _, poly_unit in tab_polys_unit:
        p0, p1, p2, p3 = [to_px(p) for p in poly_unit]
        draw.line([p0, p1, p2, p3], fill=(40, 40, 40), width=line_w)

    # 三角形の全辺
    for (v1, v2), count in edge_counts.items():
        p1 = to_px(lattice_to_unit(*v1))
        p2 = to_px(lattice_to_unit(*v2))
        is_fold = (count == 2) or ((v1, v2) in tab_edge_set)
        if is_fold:
            draw_dashed_line(draw, p1, p2, color=(80, 80, 80), width=line_w, dash_px=dash_px, gap_px=gap_px)
        else:
            draw.line([p1, p2], fill=(20, 20, 20), width=line_w)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(dpi, dpi))
    print(
        f"Saved net: {output_path} ({canvas_w}x{canvas_h} px @ {dpi} dpi, "
        f"edge={edge_mm}mm, paper={paper.upper()}, label={show_label})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a printable regular octahedron net with all 8 RGB channel-wise NOT patterns."
    )
    parser.add_argument("input", type=Path, help="入力画像パス (JPEG等)")
    parser.add_argument(
        "--crop-x",
        type=float,
        default=0.5,
        help="切り抜き正三角形の中心X (0.0=左端 〜 1.0=右端。デフォルト: 0.5)",
    )
    parser.add_argument(
        "--crop-y",
        type=float,
        default=0.5,
        help="切り抜き正三角形の中心Y (0.0=上端 〜 1.0=下端。デフォルト: 0.5)",
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=1.0,
        help="切り抜き拡大率 (1.0=最大サイズ、1.5=1.5倍ズーム。デフォルト: 1.0)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="展開図ではなく、元画像に切り抜き正三角形を重ねた確認用画像を出力する",
    )
    parser.add_argument(
        "--label",
        action="store_true",
        help="各面の下部に '000 (NONE)' 〜 '111 (RGB)' のラベルを印字する",
    )
    parser.add_argument(
        "--edge-mm",
        type=float,
        default=65.0,
        help="正三角形の1辺の長さ(mm) (A4横の目安: 65mm、A3横: 95mm。デフォルト: 65.0)",
    )
    parser.add_argument(
        "--paper",
        choices=["a4", "a3", "auto"],
        default="a4",
        help="出力用紙サイズ (デフォルト: a4)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="出力解像度(dpi) (デフォルト: 300)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="出力画像パス (デフォルト: result/not_octa_<入力名>.png)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.zoom <= 0:
        raise SystemExit("--zoom は 0 より大きい値を指定してください。")

    if args.preview:
        output_path = args.output or Path("result") / f"not_octa_preview_{args.input.stem}.png"
        save_crop_preview(
            input_path=args.input,
            output_path=output_path,
            crop_x=args.crop_x,
            crop_y=args.crop_y,
            zoom=args.zoom,
        )
    else:
        output_path = args.output or Path("result") / f"not_octa_{args.input.stem}.png"
        generate_octahedron_net(
            input_path=args.input,
            output_path=output_path,
            crop_x=args.crop_x,
            crop_y=args.crop_y,
            zoom=args.zoom,
            edge_mm=args.edge_mm,
            paper=args.paper,
            dpi=args.dpi,
            show_label=args.label,
        )