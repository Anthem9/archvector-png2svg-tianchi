"""Deterministic synthetic engineering CAD drawing benchmark suite (6 multi-element drawings).

Generates realistic architectural and structural drawings with exact Race 532537 compliant
ground-truth `reference.svg`, `instruction.md`, and anti-aliased (plus noisy scan) `input/drawing.png`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .spec import ANNOTATION_CLASS, ArcPrim, CirclePrim, LinePrim, TextPrim, VectorDrawing
from .svg_io import write_svg


def _load_clean_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def rasterize_drawing_to_png(
    drawing: VectorDrawing,
    output_path: Path,
    solid_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
    noise_sigma: float = 0.0,
    inverted: bool = False,
    seed: int = 42,
) -> Path:
    """Render a ground-truth VectorDrawing to a crisp 2x-supersampled anti-aliased PNG."""
    w, h = drawing.width, drawing.height
    scale = 2
    img = Image.new("RGB", (w * scale, h * scale), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Filled solid rectangles (e.g. solid concrete columns)
    if solid_boxes:
        for xmin, ymin, xmax, ymax in solid_boxes:
            draw.rectangle(
                [xmin * scale, ymin * scale, xmax * scale, ymax * scale],
                fill=(20, 20, 20),
            )

    # Lines
    for ln in drawing.lines:
        sw = max(2, int(round(ln.stroke_width * scale)))
        draw.line(
            [(ln.x1 * scale, ln.y1 * scale), (ln.x2 * scale, ln.y2 * scale)],
            fill=(15, 15, 15),
            width=sw,
        )

    # Arcs
    for arc in drawing.arcs:
        pts = arc.sample_points(step=0.6)
        sw = max(2, int(round(arc.stroke_width * scale)))
        xy = [(float(p[0] * scale), float(p[1] * scale)) for p in pts]
        if len(xy) >= 2:
            draw.line(xy, fill=(15, 15, 15), width=sw)

    # Circles
    for c in drawing.circles:
        sw = max(2, int(round(c.stroke_width * scale)))
        pts = c.sample_points(step=0.6)
        xy = [(float(p[0] * scale), float(p[1] * scale)) for p in pts] + [
            (float(pts[0, 0] * scale), float(pts[0, 1] * scale))
        ]
        draw.line(xy, fill=(15, 15, 15), width=sw)

    # Texts (with exact SVG baseline and -90 deg rotation support)
    for t in drawing.texts:
        fs_s = max(10, int(round(t.font_size * scale)))
        font = _load_clean_font(fs_s)
        # Measure text bbox
        tmp = Image.new("L", (10, 10), 0)
        tdraw = ImageDraw.Draw(tmp)
        try:
            tb = tdraw.textbbox((0, 0), t.text, font=font)
            tw = max(1, tb[2] - tb[0])
            th = max(1, tb[3] - tb[1])
            ox, oy = tb[0], tb[1]
        except AttributeError:
            tw, th = tdraw.textsize(t.text, font=font)
            ox, oy = 0, 0

        if abs(t.angle_deg) < 1.0:
            # Place baseline at (t.x, t.y): top is roughly y - th
            px = int(round(t.x * scale)) - ox
            py = int(round(t.y * scale)) - th - oy
            draw.text((px, py), t.text, fill=(12, 12, 12), font=font)
        else:
            # Render upright onto transparent RGBA patch, rotate, and paste around (t.x, t.y)
            pad = 12
            patch = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (255, 255, 255, 0))
            pdraw = ImageDraw.Draw(patch)
            pdraw.text((pad - ox, pad - oy), t.text, fill=(12, 12, 12, 255), font=font)
            # In SVG, rotate(-90) rotates counter-clockwise 90 deg; PIL rotate(+90) is also CCW!
            rot = patch.rotate(-t.angle_deg, expand=True, resample=Image.BICUBIC)
            rw, rh = rot.size
            # For -90 deg bottom-to-top text anchored at baseline (t.x, t.y), text extends UP (y - rh..y) and LEFT (x - rw..x)
            if t.angle_deg < -45.0:
                px = int(round(t.x * scale)) - rw + pad
                py = int(round(t.y * scale)) - rh + pad
            else:
                px = int(round(t.x * scale)) - pad
                py = int(round(t.y * scale)) - pad
            img.paste(rot, (px, py), rot)

    # Downsample 2x -> 1x with Lanczos anti-aliasing (realistic CAD raster export!)
    img = img.resize((w, h), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)

    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        # Subtle uneven scanner illumination + Gaussian noise
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        illum = -10.0 * (xx / max(w, 1)) - 8.0 * (yy / max(h, 1))
        noise = rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + illum[:, :, None] + noise, 0.0, 255.0)

    if inverted:
        arr = 255.0 - arr

    out = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(output_path, format="PNG")
    return output_path


# --- Reusable CAD Geometry Builders ---


def _add_rect(
    d: VectorDrawing,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    semantic: Optional[str] = None,
    sw: float = 1.6,
) -> None:
    d.lines.append(LinePrim(x0, y0, x1, y0, semantic=semantic, stroke_width=sw))
    d.lines.append(LinePrim(x1, y0, x1, y1, semantic=semantic, stroke_width=sw))
    d.lines.append(LinePrim(x1, y1, x0, y1, semantic=semantic, stroke_width=sw))
    d.lines.append(LinePrim(x0, y1, x0, y0, semantic=semantic, stroke_width=sw))


def _add_frame_and_title_block(d: VectorDrawing, title_code: str) -> None:
    w, h = d.width, d.height
    # Outer drawing border (unlabeled per Race 532537 spec)
    _add_rect(d, 24, 24, w - 24, h - 24, semantic=None, sw=2.0)
    # Bottom-right title block grid (unlabeled)
    tb_x0, tb_y0 = w - 310, h - 110
    d.lines.append(LinePrim(tb_x0, tb_y0, w - 24, tb_y0, semantic=None, stroke_width=1.6))
    d.lines.append(LinePrim(tb_x0, tb_y0, tb_x0, h - 24, semantic=None, stroke_width=1.6))
    d.lines.append(LinePrim(tb_x0, tb_y0 + 42, w - 24, tb_y0 + 42, semantic=None, stroke_width=1.4))
    d.lines.append(LinePrim(tb_x0 + 130, tb_y0 + 42, tb_x0 + 130, h - 24, semantic=None, stroke_width=1.4))
    d.texts.append(TextPrim(tb_x0 + 16, tb_y0 + 30, title_code, font_size=18.0))
    d.texts.append(TextPrim(tb_x0 + 16, tb_y0 + 74, "1:100", font_size=16.0))
    d.texts.append(TextPrim(tb_x0 + 148, tb_y0 + 74, "CAD01", font_size=16.0))


def _add_axis_grid(
    d: VectorDrawing,
    gx_list: List[Tuple[float, str]],
    gy_list: List[Tuple[float, str]],
    x_span: Tuple[float, float],
    y_span: Tuple[float, float],
    bubble_r: float = 19.0,
) -> None:
    """Add architectural/structural axis grid lines (`grid`) and circular bubbles (`annotation`)."""
    y_top, y_bot = y_span
    x_left, x_right = x_span

    for gx, label_txt in gx_list:
        d.lines.append(LinePrim(gx, y_top, gx, y_bot, semantic="grid", stroke_width=1.2))
        cy_top = y_top - bubble_r
        d.circles.append(CirclePrim(gx, cy_top, bubble_r, semantic=ANNOTATION_CLASS, stroke_width=1.5))
        # Center short label inside bubble
        d.texts.append(TextPrim(gx - 6.0 * len(label_txt), cy_top + 7.5, label_txt, font_size=20.0))

    for gy, label_txt in gy_list:
        d.lines.append(LinePrim(x_left, gy, x_right, gy, semantic="grid", stroke_width=1.2))
        cx_left = x_left - bubble_r
        d.circles.append(CirclePrim(cx_left, gy, bubble_r, semantic=ANNOTATION_CLASS, stroke_width=1.5))
        d.texts.append(TextPrim(cx_left - 6.0 * len(label_txt), gy + 7.5, label_txt, font_size=20.0))


def _add_h_dimension_chain(
    d: VectorDrawing,
    xs: List[float],
    y_dim: float,
    labels: List[str],
    ext_to_y: float,
) -> None:
    """Add horizontal CAD dimension chain with extension lines, 45-deg ticks, and numbers."""
    d.lines.append(LinePrim(xs[0] - 12, y_dim, xs[-1] + 12, y_dim, semantic=ANNOTATION_CLASS, stroke_width=1.3))
    for x in xs:
        d.lines.append(LinePrim(x, y_dim - 8, x, ext_to_y, semantic=ANNOTATION_CLASS, stroke_width=1.2))
        # 45-deg architectural tick mark
        d.lines.append(LinePrim(x - 6, y_dim + 6, x + 6, y_dim - 6, semantic=ANNOTATION_CLASS, stroke_width=1.5))
    for i, lbl in enumerate(labels):
        xm = 0.5 * (xs[i] + xs[i + 1])
        d.texts.append(TextPrim(xm - 5.5 * len(lbl), y_dim - 8, lbl, font_size=18.0))


def _add_v_dimension_chain(
    d: VectorDrawing,
    ys: List[float],
    x_dim: float,
    labels: List[str],
    ext_to_x: float,
) -> None:
    """Add vertical CAD dimension chain with -90 deg rotated numbers."""
    d.lines.append(LinePrim(x_dim, ys[0] - 12, x_dim, ys[-1] + 12, semantic=ANNOTATION_CLASS, stroke_width=1.3))
    for y in ys:
        d.lines.append(LinePrim(x_dim - 8, y, ext_to_x, y, semantic=ANNOTATION_CLASS, stroke_width=1.2))
        d.lines.append(LinePrim(x_dim - 6, y + 6, x_dim + 6, y - 6, semantic=ANNOTATION_CLASS, stroke_width=1.5))
    for i, lbl in enumerate(labels):
        ym = 0.5 * (ys[i] + ys[i + 1])
        d.texts.append(TextPrim(x_dim - 8, ym + 5.5 * len(lbl), lbl, font_size=18.0, angle_deg=-90.0))


def _add_double_wall_h(
    d: VectorDrawing,
    x1: float,
    x2: float,
    yc: float,
    thickness: float = 16.0,
    cap_left: bool = False,
    cap_right: bool = False,
    semantic: str = "wall",
) -> None:
    ht = 0.5 * thickness
    d.lines.append(LinePrim(x1, yc - ht, x2, yc - ht, semantic=semantic, stroke_width=2.0))
    d.lines.append(LinePrim(x1, yc + ht, x2, yc + ht, semantic=semantic, stroke_width=2.0))
    if cap_left:
        d.lines.append(LinePrim(x1, yc - ht, x1, yc + ht, semantic=semantic, stroke_width=2.0))
    if cap_right:
        d.lines.append(LinePrim(x2, yc - ht, x2, yc + ht, semantic=semantic, stroke_width=2.0))


def _add_double_wall_v(
    d: VectorDrawing,
    xc: float,
    y1: float,
    y2: float,
    thickness: float = 16.0,
    cap_top: bool = False,
    cap_bot: bool = False,
    semantic: str = "wall",
) -> None:
    ht = 0.5 * thickness
    d.lines.append(LinePrim(xc - ht, y1, xc - ht, y2, semantic=semantic, stroke_width=2.0))
    d.lines.append(LinePrim(xc + ht, y1, xc + ht, y2, semantic=semantic, stroke_width=2.0))
    if cap_top:
        d.lines.append(LinePrim(xc - ht, y1, xc + ht, y1, semantic=semantic, stroke_width=2.0))
    if cap_bot:
        d.lines.append(LinePrim(xc - ht, y2, xc + ht, y2, semantic=semantic, stroke_width=2.0))


def _add_window_h(d: VectorDrawing, x1: float, x2: float, yc: float, thickness: float = 16.0) -> None:
    """Standard 4-line architectural window (`glass`)."""
    ht = 0.5 * thickness
    d.lines.append(LinePrim(x1, yc - ht, x2, yc - ht, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(x1, yc - 2.5, x2, yc - 2.5, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(x1, yc + 2.5, x2, yc + 2.5, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(x1, yc + ht, x2, yc + ht, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(x1, yc - ht, x1, yc + ht, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(x2, yc - ht, x2, yc + ht, semantic="glass", stroke_width=1.5))


def _add_window_v(d: VectorDrawing, xc: float, y1: float, y2: float, thickness: float = 16.0) -> None:
    ht = 0.5 * thickness
    d.lines.append(LinePrim(xc - ht, y1, xc - ht, y2, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(xc - 2.5, y1, xc - 2.5, y2, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(xc + 2.5, y1, xc + 2.5, y2, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(xc + ht, y1, xc + ht, y2, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(xc - ht, y1, xc + ht, y1, semantic="glass", stroke_width=1.5))
    d.lines.append(LinePrim(xc - ht, y2, xc + ht, y2, semantic="glass", stroke_width=1.5))


def _add_single_door(
    d: VectorDrawing,
    hinge_x: float,
    hinge_y: float,
    r: float,
    leaf_dx: float,
    leaf_dy: float,
    open_dx: float,
    open_dy: float,
    semantic: str = "single_leaf_door",
) -> None:
    """Add door leaf line + 90-deg quarter-circle swing arc."""
    lx, ly = hinge_x + leaf_dx * r, hinge_y + leaf_dy * r
    ox, oy = hinge_x + open_dx * r, hinge_y + open_dy * r
    d.lines.append(LinePrim(hinge_x, hinge_y, lx, ly, semantic=semantic, stroke_width=1.7))
    # Cross product determines SVG sweep direction (screen Y-down: positive cross -> sweep=1)
    cross = leaf_dx * open_dy - leaf_dy * open_dx
    sweep = 1 if cross > 0 else 0
    d.arcs.append(
        ArcPrim(
            x1=lx,
            y1=ly,
            x2=ox,
            y2=oy,
            r=r,
            large_arc=0,
            sweep=sweep,
            semantic=semantic,
            stroke_width=1.4,
        )
    )


def _add_stairs_h(
    d: VectorDrawing,
    x0: float,
    y0: float,
    width: float,
    height: float,
    n_steps: int = 9,
) -> None:
    """Add horizontal stair flight (vertical tread lines + top/bottom stringers + arrow)."""
    d.lines.append(LinePrim(x0, y0, x0 + width, y0, semantic="stairs", stroke_width=1.6))
    d.lines.append(LinePrim(x0, y0 + height, x0 + width, y0 + height, semantic="stairs", stroke_width=1.6))
    step_dx = width / float(n_steps - 1)
    for k in range(n_steps):
        xk = x0 + k * step_dx
        d.lines.append(LinePrim(xk, y0, xk, y0 + height, semantic="stairs", stroke_width=1.5))
    # Direction arrow along middle
    ym = y0 + 0.5 * height
    d.lines.append(LinePrim(x0 + 8, ym, x0 + width - 8, ym, semantic="stairs", stroke_width=1.4))
    d.lines.append(LinePrim(x0 + width - 18, ym - 8, x0 + width - 8, ym, semantic="stairs", stroke_width=1.4))
    d.lines.append(LinePrim(x0 + width - 18, ym + 8, x0 + width - 8, ym, semantic="stairs", stroke_width=1.4))


def _add_elevator(d: VectorDrawing, x0: float, y0: float, x1: float, y1: float) -> None:
    _add_rect(d, x0, y0, x1, y1, semantic="elevator", sw=1.8)
    d.lines.append(LinePrim(x0, y0, x1, y1, semantic="elevator", stroke_width=1.5))
    d.lines.append(LinePrim(x1, y0, x0, y1, semantic="elevator", stroke_width=1.5))


# --- 6 Realistic Engineering CAD Cases ---


def build_case_001_residential(w: int = 1280, h: int = 960) -> Tuple[VectorDrawing, List[Tuple[float, float, float, float]], str]:
    """Case 001: Architectural Residential Floor Plan."""
    d = VectorDrawing(width=w, height=h)
    solids: List[Tuple[float, float, float, float]] = []
    _add_frame_and_title_block(d, "ARCH-01")

    gxs = [(240.0, "1"), (540.0, "2"), (840.0, "3"), (1100.0, "4")]
    gys = [(220.0, "A"), (500.0, "B"), (760.0, "C")]
    _add_axis_grid(d, gxs, gys, x_span=(170.0, 1140.0), y_span=(150.0, 810.0))

    # Top horizontal dimension chain & left vertical dimension chain (cleanly outside axis bubbles!)
    _add_h_dimension_chain(d, [240.0, 540.0, 840.0, 1100.0], 82.0, ["3600", "3600", "3000"], 104.0)
    _add_v_dimension_chain(d, [220.0, 500.0, 760.0], 92.0, ["3300", "3100"], 120.0)

    # Exterior double-line walls with window openings (top & right) and double door (bottom)
    # Top wall (y=220): window on [330, 450] and [630, 750]
    _add_double_wall_h(d, 240, 330, 220, 16, cap_left=False, cap_right=True)
    _add_window_h(d, 330, 450, 220, 16)
    _add_double_wall_h(d, 450, 630, 220, 16, cap_left=True, cap_right=True)
    _add_window_h(d, 630, 750, 220, 16)
    _add_double_wall_h(d, 750, 1100, 220, 16, cap_left=True, cap_right=False)

    # Bottom wall (y=760): double-leaf entry door on [630, 750]
    _add_double_wall_h(d, 240, 630, 760, 16, cap_right=True)
    _add_single_door(d, 630, 752, 60.0, 0.0, -1.0, 1.0, 0.0, semantic="double_leaf_door")
    _add_single_door(d, 750, 752, 60.0, 0.0, -1.0, -1.0, 0.0, semantic="double_leaf_door")
    _add_double_wall_h(d, 750, 1100, 760, 16, cap_left=True)

    # Left wall (x=240): window on [300, 420]
    _add_double_wall_v(d, 240, 220, 300, 16, cap_bot=True)
    _add_window_v(d, 240, 300, 420, 16)
    _add_double_wall_v(d, 240, 420, 760, 16, cap_top=True)

    # Right wall (x=1100)
    _add_double_wall_v(d, 1100, 220, 760, 16)

    # Interior partition walls with single-leaf doors
    _add_double_wall_h(d, 248, 390, 500, 14, cap_right=True)
    _add_single_door(d, 390, 493, 56.0, 0.0, -1.0, 1.0, 0.0, semantic="single_leaf_door")
    _add_double_wall_h(d, 446, 840, 500, 14, cap_left=True)

    _add_double_wall_v(d, 540, 228, 370, 14, cap_bot=True)
    _add_single_door(d, 547, 370, 54.0, 1.0, 0.0, 0.0, 1.0, semantic="single_leaf_door")
    _add_double_wall_v(d, 540, 424, 500, 14, cap_top=True)

    # Concrete columns at major grid intersections (hollow outline rectangles)
    for cx, cy in [(240, 220), (540, 220), (840, 220), (1100, 220), (240, 760), (840, 760), (1100, 760)]:
        _add_rect(d, cx - 15, cy - 15, cx + 15, cy + 15, semantic="concrete_column", sw=2.0)

    # Stairs flight in upper-right core (between x=870..1070, y=260..390)
    _add_stairs_h(d, 870, 265, 192, 115, n_steps=9)

    # Elevator shaft below stairs (x=895..1045, y=545..695)
    _add_elevator(d, 895, 545, 1045, 695)

    # Labels
    d.texts.append(TextPrim(350, 355, "ROOM1", font_size=20.0))
    d.texts.append(TextPrim(640, 355, "ROOM2", font_size=20.0))
    d.texts.append(TextPrim(350, 645, "HALL", font_size=20.0))
    d.texts.append(TextPrim(930, 440, "ST1", font_size=18.0))
    d.texts.append(TextPrim(672, 672, "M2", font_size=18.0))

    inst = (
        "# 建筑首层平面图（001）\n"
        "- 专业：建筑施工图（比例 1:100）\n"
        "- 包含轴网、墙体、门窗、混凝土柱、楼梯、电梯井及尺寸标注。\n"
    )
    return (d, solids, inst)


def build_case_002_structural_beams(w: int = 1280, h: int = 960) -> Tuple[VectorDrawing, List[Tuple[float, float, float, float]], str]:
    """Case 002: Structural Beam-Column Framing Plan with Solid Columns & Rebar Callouts."""
    d = VectorDrawing(width=w, height=h)
    solids: List[Tuple[float, float, float, float]] = []
    _add_frame_and_title_block(d, "STR-02")

    gxs = [(240.0, "1"), (540.0, "2"), (840.0, "3"), (1100.0, "4")]
    gys = [(230.0, "A"), (510.0, "B"), (760.0, "C")]
    _add_axis_grid(d, gxs, gys, x_span=(170.0, 1140.0), y_span=(155.0, 810.0))

    _add_h_dimension_chain(d, [240.0, 540.0, 840.0, 1100.0], 82.0, ["6000", "6000", "5400"], 106.0)
    _add_v_dimension_chain(d, [230.0, 510.0, 760.0], 92.0, ["5600", "5000"], 120.0)

    # Solid-filled concrete columns at all 12 grid nodes!
    for gx, _ in gxs:
        for gy, _ in gys:
            box = (gx - 18.0, gy - 18.0, gx + 18.0, gy + 18.0)
            solids.append(box)
            _add_rect(d, *box, semantic="concrete_column", sw=2.0)

    # Horizontal primary concrete beams between columns
    for gy, _ in gys:
        for i in range(len(gxs) - 1):
            x1 = gxs[i][0] + 18.0
            x2 = gxs[i + 1][0] - 18.0
            _add_double_wall_h(d, x1, x2, gy, 18.0, semantic="concrete_beam")

    # Vertical primary concrete beams between columns
    for gx, _ in gxs:
        for j in range(len(gys) - 1):
            y1 = gys[j][0] + 18.0
            y2 = gys[j + 1][0] - 18.0
            _add_double_wall_v(d, gx, y1, y2, 18.0, semantic="concrete_beam")

    # Rebar detail bars inside spans with official 6B25 / 6Φ25 callouts
    d.lines.append(LinePrim(310, 360, 470, 360, semantic="rebar", stroke_width=3.2))
    d.texts.append(TextPrim(345, 345, "6B25", font_size=19.0))
    d.lines.append(LinePrim(610, 620, 770, 620, semantic="rebar", stroke_width=3.2))
    d.texts.append(TextPrim(645, 605, "6Φ25", font_size=19.0))

    # Beam & column labels
    d.texts.append(TextPrim(365, 206, "KL1", font_size=19.0))
    d.texts.append(TextPrim(665, 206, "KL2", font_size=19.0))
    d.texts.append(TextPrim(365, 486, "KL3", font_size=19.0))
    d.texts.append(TextPrim(268, 275, "KZ1", font_size=18.0))

    inst = (
        "# 结构梁平法施工图（002）\n"
        "- 专业：结构施工图（比例 1:100）\n"
        "- 包含轴网、混凝土柱、混凝土梁、钢筋及平法标注（6B25/6Φ25）。\n"
    )
    return (d, solids, inst)


def build_case_003_office_core(w: int = 1280, h: int = 960) -> Tuple[VectorDrawing, List[Tuple[float, float, float, float]], str]:
    """Case 003: Office Core with Curtain Wall Glass, Unequal-Leaf Double Door, and 45-deg Wall."""
    d = VectorDrawing(width=w, height=h)
    solids: List[Tuple[float, float, float, float]] = []
    _add_frame_and_title_block(d, "ARCH-03")

    gxs = [(240.0, "1"), (560.0, "2"), (880.0, "3"), (1100.0, "4")]
    gys = [(220.0, "A"), (520.0, "B"), (760.0, "C")]
    _add_axis_grid(d, gxs, gys, x_span=(170.0, 1140.0), y_span=(150.0, 810.0))

    _add_h_dimension_chain(d, [240.0, 560.0, 880.0, 1100.0], 82.0, ["4800", "4800", "3300"], 104.0)
    _add_v_dimension_chain(d, [220.0, 520.0, 760.0], 92.0, ["4500", "3600"], 120.0)

    # Top facade curtain wall (`glass`) spanning between columns
    _add_window_h(d, 260, 540, 220, 16)
    _add_window_h(d, 580, 860, 220, 16)
    _add_double_wall_h(d, 880, 1100, 220, 16)

    # Bottom wall with unequal-leaf double door (r1=76, r2=42)
    _add_double_wall_h(d, 240, 420, 760, 16, cap_right=True)
    _add_single_door(d, 420, 752, 76.0, 0.0, -1.0, 1.0, 0.0, semantic="unequal_leaf_double_door")
    _add_single_door(d, 538, 752, 42.0, 0.0, -1.0, -1.0, 0.0, semantic="unequal_leaf_double_door")
    _add_double_wall_h(d, 538, 1100, 760, 16, cap_left=True)

    # Side walls
    _add_double_wall_v(d, 240, 220, 760, 16)
    _add_double_wall_v(d, 1100, 220, 760, 16)

    # 45-degree angled interior double-line wall (from (310, 540) to (470, 380))
    off = 6.0  # perpendicular offset ~ 12*sqrt(2)/2 -> spacing ~ 17px
    d.lines.append(LinePrim(310 - off, 540 - off, 470 - off, 380 - off, semantic="wall", stroke_width=2.0))
    d.lines.append(LinePrim(310 + off, 540 + off, 470 + off, 380 + off, semantic="wall", stroke_width=2.0))

    # Solid concrete columns
    for cx, cy in [(240, 220), (560, 220), (880, 220), (1100, 220), (240, 760), (880, 760), (1100, 760)]:
        box = (cx - 16.0, cy - 16.0, cx + 16.0, cy + 16.0)
        solids.append(box)
        _add_rect(d, *box, semantic="concrete_column", sw=2.0)

    # Core stairs + elevator
    _add_stairs_h(d, 620, 560, 210, 120, n_steps=10)
    _add_elevator(d, 910, 280, 1055, 430)

    d.texts.append(TextPrim(335, 315, "OFFICE", font_size=20.0))
    d.texts.append(TextPrim(675, 355, "LOBBY", font_size=20.0))
    d.texts.append(TextPrim(450, 655, "ZM1", font_size=18.0))

    inst = (
        "# 办公楼标准层平面图（003）\n"
        "- 专业：建筑施工图（比例 1:100）\n"
        "- 包含玻璃幕墙、子母门、斜向隔墙、实心柱、电梯井与楼梯。\n"
    )
    return (d, solids, inst)


def build_case_004_foundation_piles(w: int = 1280, h: int = 960) -> Tuple[VectorDrawing, List[Tuple[float, float, float, float]], str]:
    """Case 004: Structural Foundation & Pile Cap Plan."""
    d = VectorDrawing(width=w, height=h)
    solids: List[Tuple[float, float, float, float]] = []
    _add_frame_and_title_block(d, "FND-04")

    gxs = [(300.0, "1"), (660.0, "2"), (1020.0, "3")]
    gys = [(280.0, "A"), (640.0, "B")]
    _add_axis_grid(d, gxs, gys, x_span=(180.0, 1130.0), y_span=(160.0, 790.0))

    _add_h_dimension_chain(d, [300.0, 660.0, 1020.0], 82.0, ["7200", "7200"], 108.0)
    _add_v_dimension_chain(d, [280.0, 640.0], 92.0, ["7200"], 124.0)

    # 6 pile-cap foundations enclosing concrete columns + 4 corner piles each
    for gx, _ in gxs:
        for gy, _ in gys:
            # Outer pile cap (`foundation`)
            fx0, fy0, fx1, fy1 = gx - 88, gy - 88, gx + 88, gy + 88
            _add_rect(d, fx0, fy0, fx1, fy1, semantic="foundation", sw=1.9)
            # Inner column (`concrete_column`)
            cx0, cy0, cx1, cy1 = gx - 20, gy - 20, gx + 20, gy + 20
            _add_rect(d, cx0, cy0, cx1, cy1, semantic="concrete_column", sw=2.0)
            # 4 piles inside cap corners
            for dx in (-48.0, 48.0):
                for dy in (-48.0, 48.0):
                    d.circles.append(CirclePrim(gx + dx, gy + dy, 13.0, semantic="pile", stroke_width=1.6))

    d.texts.append(TextPrim(260, 405, "CT1", font_size=19.0))
    d.texts.append(TextPrim(620, 405, "CT2", font_size=19.0))
    d.texts.append(TextPrim(980, 405, "CT3", font_size=19.0))
    d.texts.append(TextPrim(260, 765, "JC1", font_size=19.0))

    inst = (
        "# 基础与桩位平面图（004）\n"
        "- 专业：结构施工图（基础图，比例 1:100）\n"
        "- 包含轴网、独立承台基础（foundation）、桩（pile）与混凝土柱（concrete_column）。\n"
    )
    return (d, solids, inst)


def build_case_005_garage_parking(w: int = 1280, h: int = 960) -> Tuple[VectorDrawing, List[Tuple[float, float, float, float]], str]:
    """Case 005: Underground Garage & Parking Space Plan."""
    d = VectorDrawing(width=w, height=h)
    solids: List[Tuple[float, float, float, float]] = []
    _add_frame_and_title_block(d, "GAR-05")

    gxs = [(230.0, "1"), (520.0, "2"), (810.0, "3"), (1100.0, "4")]
    gys = [(220.0, "A"), (500.0, "B"), (760.0, "C")]
    _add_axis_grid(d, gxs, gys, x_span=(165.0, 1140.0), y_span=(150.0, 810.0))

    _add_h_dimension_chain(d, [230.0, 520.0, 810.0, 1100.0], 82.0, ["7800", "7800", "7800"], 104.0)
    _add_v_dimension_chain(d, [220.0, 500.0, 760.0], 90.0, ["7500", "7000"], 118.0)

    # Perimeter concrete wall with double-leaf garage entry door
    _add_double_wall_h(d, 230, 1100, 220, 16)
    _add_double_wall_h(d, 230, 590, 760, 16, cap_right=True)
    _add_single_door(d, 590, 752, 58.0, 0.0, -1.0, 1.0, 0.0, semantic="double_leaf_door")
    _add_single_door(d, 706, 752, 58.0, 0.0, -1.0, -1.0, 0.0, semantic="double_leaf_door")
    _add_double_wall_h(d, 706, 1100, 760, 16, cap_left=True)
    _add_double_wall_v(d, 230, 220, 760, 16)
    _add_double_wall_v(d, 1100, 220, 760, 16)

    # Grid columns
    for gx, _ in gxs:
        for gy, _ in gys:
            _add_rect(d, gx - 16, gy - 16, gx + 16, gy + 16, semantic="concrete_column", sw=2.0)

    # Row of 4 rectangular parking bays in upper zone (y=265..435)
    bay_w, bay_h = 84.0, 168.0
    for k in range(4):
        bx0 = 285.0 + k * (bay_w + 10.0)
        _add_rect(d, bx0, 265.0, bx0 + bay_w, 265.0 + bay_h, semantic="parking_space", sw=1.5)
        d.texts.append(TextPrim(bx0 + 30, 360, f"P{k + 1}", font_size=18.0))

    # Core elevator & stairs on right
    _add_elevator(d, 865, 270, 1020, 425)
    _add_stairs_h(d, 845, 560, 200, 120, n_steps=9)

    inst = (
        "# 地下车库平面图（005）\n"
        "- 专业：建筑施工图（地下车库，比例 1:100）\n"
        "- 包含车位（parking_space）、柱网、墙体、双开门、楼梯与电梯井。\n"
    )
    return (d, solids, inst)


def build_case_006_noisy_scan(w: int = 1280, h: int = 960) -> Tuple[VectorDrawing, List[Tuple[float, float, float, float]], str]:
    """Case 006: Noisy Scanned Architectural Plan Stress Test (Gaussian noise + shading)."""
    d, solids, _ = build_case_001_residential(w, h)
    inst = (
        "# 建筑档案扫描图重建（006）\n"
        "- 专业：建筑施工图（扫描件去噪与自适应阈值鲁棒性压力测试，比例 1:100）\n"
        "- 包含轴网、墙体、窗、单开门、双开门、柱、楼梯与电梯。\n"
    )
    return (d, solids, inst)


def generate_synthetic_suite(benchmark_dir: Path) -> List[Dict[str, object]]:
    """Generate all 6 synthetic CAD cases in official Tianchi directory layout."""
    benchmark_dir = Path(benchmark_dir)
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("001", "Residential Floor Plan", "住宅首层建筑平面图", "architecture", build_case_001_residential, 0.0, False),
        ("002", "Structural Beam-Column Plan", "结构梁柱平法配筋图", "structure", build_case_002_structural_beams, 0.0, False),
        ("003", "Office Core & Angled Plan", "办公楼核心筒与幕墙平面图", "architecture", build_case_003_office_core, 0.0, False),
        ("004", "Foundation & Pile Cap Plan", "基础承台与桩位平面图", "structure", build_case_004_foundation_piles, 0.0, False),
        ("005", "Underground Garage Plan", "地下车库与停车位平面图", "architecture", build_case_005_garage_parking, 0.0, False),
        ("006", "Noisy Scanned Blueprint", "扫描噪点建筑平面压力测试图", "architecture", build_case_006_noisy_scan, 11.0, False),
    ]

    metas: List[Dict[str, object]] = []
    for cid, title, title_zh, disc, builder, noise_sigma, inv in specs:
        case_dir = benchmark_dir / cid
        (case_dir / "input").mkdir(parents=True, exist_ok=True)
        drawing, solids, inst_text = builder()
        write_svg(drawing, case_dir / "reference.svg")
        (case_dir / "instruction.md").write_text(inst_text, encoding="utf-8")
        rasterize_drawing_to_png(
            drawing,
            case_dir / "input" / "drawing.png",
            solid_boxes=solids,
            noise_sigma=noise_sigma,
            inverted=inv,
            seed=100 + int(cid),
        )
        metas.append(
            {
                "case_id": cid,
                "title": title,
                "title_zh": title_zh,
                "discipline": disc,
                "noise_sigma": noise_sigma,
                "ref_primitives": drawing.primitive_count,
            }
        )
    return metas
