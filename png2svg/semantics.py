"""Deterministic engineering semantic classifier for Tianchi Race 532537 (30 classes + annotation).

Assigns `data-semantic-name` using pure geometric, topological, and text-context rules with
conservative precision guards (false-positive target classes heavily penalize macro-average F1).
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .instruction_parser import InstructionContext
from .spec import ANNOTATION_CLASS, ArcPrim, CirclePrim, LinePrim, TextPrim, VectorDrawing


def _point_to_seg_dist(px: float, py: float, ln: LinePrim) -> float:
    dx = ln.x2 - ln.x1
    dy = ln.y2 - ln.y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - ln.x1, py - ln.y1)
    t = max(0.0, min(1.0, ((px - ln.x1) * dx + (py - ln.y1) * dy) / l2))
    return math.hypot(px - (ln.x1 + t * dx), py - (ln.y1 + t * dy))


def _point_to_infinite_line_dist(px: float, py: float, ln: LinePrim) -> float:
    dx = ln.x2 - ln.x1
    dy = ln.y2 - ln.y1
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return math.hypot(px - ln.x1, py - ln.y1)
    return abs(dy * px - dx * py + ln.x2 * ln.y1 - ln.y2 * ln.x1) / length


def _is_horizontal(ln: LinePrim, tol_deg: float = 2.0) -> bool:
    ang = ln.angle_deg
    return ang <= tol_deg or (180.0 - ang) <= tol_deg


def _is_vertical(ln: LinePrim, tol_deg: float = 2.0) -> bool:
    return abs(ln.angle_deg - 90.0) <= tol_deg


def _find_closed_orthogonal_rectangles(
    lines: List[LinePrim],
    min_side: float = 10.0,
    max_side: float = 350.0,
    corner_tol: float = 6.0,
) -> List[Tuple[float, float, float, float, List[int]]]:
    """Find closed axis-aligned rectangles formed by 4 H/V segments.

    Returns list of (xmin, ymin, xmax, ymax, [top_i, bot_i, left_i, right_i]).
    """
    h_segs: List[Tuple[int, float, float, float]] = []  # (idx, y, x1, x2)
    v_segs: List[Tuple[int, float, float, float]] = []  # (idx, x, y1, y2)

    for i, ln in enumerate(lines):
        L = ln.length
        if L < min_side or L > max_side:
            continue
        if _is_horizontal(ln):
            y = 0.5 * (ln.y1 + ln.y2)
            x1, x2 = min(ln.x1, ln.x2), max(ln.x1, ln.x2)
            h_segs.append((i, y, x1, x2))
        elif _is_vertical(ln):
            x = 0.5 * (ln.x1 + ln.x2)
            y1, y2 = min(ln.y1, ln.y2), max(ln.y1, ln.y2)
            v_segs.append((i, x, y1, y2))

    rects: List[Tuple[float, float, float, float, List[int]]] = []
    seen_boxes: Set[Tuple[int, int, int, int]] = set()

    for a in range(len(h_segs)):
        ia, ya, xa1, xa2 = h_segs[a]
        wa = xa2 - xa1
        for b in range(a + 1, len(h_segs)):
            ib, yb, xb1, xb2 = h_segs[b]
            dy = abs(yb - ya)
            if dy < min_side or dy > max_side:
                continue
            if abs(xa1 - xb1) > corner_tol or abs(xa2 - xb2) > corner_tol:
                continue
            ymin, ymax = (ya, yb) if ya < yb else (yb, ya)
            xmin = 0.5 * (xa1 + xb1)
            xmax = 0.5 * (xa2 + xb2)
            if not (min_side <= (xmax - xmin) <= max_side):
                continue

            # Find matching left and right vertical edges
            left_idx = None
            right_idx = None
            for iv, xv, yv1, yv2 in v_segs:
                if abs(yv1 - ymin) <= corner_tol and abs(yv2 - ymax) <= corner_tol:
                    if abs(xv - xmin) <= corner_tol:
                        left_idx = iv
                    elif abs(xv - xmax) <= corner_tol:
                        right_idx = iv
            if left_idx is not None and right_idx is not None:
                key = (int(round(xmin / 4)), int(round(ymin / 4)), int(round(xmax / 4)), int(round(ymax / 4)))
                if key not in seen_boxes:
                    seen_boxes.add(key)
                    rects.append((xmin, ymin, xmax, ymax, [ia, ib, left_idx, right_idx]))

    return rects


def _tag_frame_and_title_block(
    lines: List[LinePrim],
    w: int,
    h: int,
) -> Set[int]:
    """Identify drawing outer border frame and bottom-right title block (must stay unlabeled)."""
    locked_unlabeled: Set[int] = set()
    margin_x = 0.055 * w
    margin_y = 0.055 * h

    # Outer border frame lines near image perimeter spanning >= 55% of width/height
    border_xmin, border_xmax = w * 0.08, w * 0.92
    border_ymin, border_ymax = h * 0.08, h * 0.92

    for i, ln in enumerate(lines):
        if _is_horizontal(ln) and ln.length >= 0.55 * w:
            ym = 0.5 * (ln.y1 + ln.y2)
            if ym <= margin_y or ym >= h - margin_y:
                locked_unlabeled.add(i)
                border_xmin = min(border_xmin, min(ln.x1, ln.x2))
                border_xmax = max(border_xmax, max(ln.x1, ln.x2))
        elif _is_vertical(ln) and ln.length >= 0.55 * h:
            xm = 0.5 * (ln.x1 + ln.x2)
            if xm <= margin_x or xm >= w - margin_x:
                locked_unlabeled.add(i)
                border_ymin = min(border_ymin, min(ln.y1, ln.y2))
                border_ymax = max(border_ymax, max(ln.y1, ln.y2))

    # Bottom-right title block: lines strictly inside bottom-right corner box touching the border
    tb_x_start = w * 0.68
    tb_y_start = h * 0.80
    # Check if there are horizontal/vertical divider lines anchored to bottom/right border
    tb_candidates = []
    for i, ln in enumerate(lines):
        if i in locked_unlabeled:
            continue
        x_lo, x_hi = min(ln.x1, ln.x2), max(ln.x1, ln.x2)
        y_lo, y_hi = min(ln.y1, ln.y2), max(ln.y1, ln.y2)
        if x_lo >= tb_x_start and y_lo >= tb_y_start:
            if abs(x_hi - border_xmax) <= 12.0 or abs(y_hi - border_ymax) <= 12.0:
                tb_candidates.append(i)

    if len(tb_candidates) >= 2:
        # Lock all orthogonal lines strictly within the title block bounding box
        tx0 = min(min(lines[i].x1, lines[i].x2) for i in tb_candidates) - 3.0
        ty0 = min(min(lines[i].y1, lines[i].y2) for i in tb_candidates) - 3.0
        for i, ln in enumerate(lines):
            if i in locked_unlabeled:
                continue
            if (_is_horizontal(ln) or _is_vertical(ln)) and (
                min(ln.x1, ln.x2) >= tx0
                and max(ln.x1, ln.x2) <= border_xmax + 5.0
                and min(ln.y1, ln.y2) >= ty0
                and max(ln.y1, ln.y2) <= border_ymax + 5.0
            ):
                locked_unlabeled.add(i)

    return locked_unlabeled


def _tag_axis_bubbles_and_grid(
    lines: List[LinePrim],
    circles: List[CirclePrim],
    texts: List[TextPrim],
    locked: Set[int],
    w: int,
    h: int,
) -> Tuple[List[float], List[float]]:
    """Classify axis bubbles (`annotation`) and axis grid lines (`grid`).

    Returns (grid_xs, grid_ys) coordinates of detected vertical/horizontal axis lines.
    """
    bubble_indices: List[int] = []
    axis_re = re.compile(r"^[0-9]{1,2}$|^[A-HJ-NP-Z]{1,2}$|^[0-9]/[A-Z]$|^[A-Z]/[0-9]$")

    # Detect axis bubbles: circles of radius 9..42px containing axis text OR aligned in margin rows/cols
    cand_circs = [i for i, c in enumerate(circles) if 9.0 <= c.r <= 42.0]
    for i in cand_circs:
        c = circles[i]
        # Check if an axis-like text sits inside this circle
        has_axis_text = False
        for t in texts:
            if t.bbox is not None:
                tcx = 0.5 * (t.bbox[0] + t.bbox[2])
                tcy = 0.5 * (t.bbox[1] + t.bbox[3])
            else:
                tcx, tcy = t.x, t.y - 0.35 * t.font_size
            if math.hypot(tcx - c.cx, tcy - c.cy) <= c.r * 0.95:
                if axis_re.match(t.text.strip().upper()) or len(t.text.strip()) <= 2:
                    has_axis_text = True
                    break
        if has_axis_text:
            bubble_indices.append(i)

    # Also detect aligned margin bubbles (even if OCR missed a glyph)
    for i in cand_circs:
        if i in bubble_indices:
            continue
        c = circles[i]
        same_row = sum(
            1 for j in cand_circs if j != i and abs(circles[j].cy - c.cy) <= 6.0 and abs(circles[j].r - c.r) <= 4.0
        )
        same_col = sum(
            1 for j in cand_circs if j != i and abs(circles[j].cx - c.cx) <= 6.0 and abs(circles[j].r - c.r) <= 4.0
        )
        near_margin = (c.cy <= 0.22 * h or c.cy >= 0.78 * h or c.cx <= 0.22 * w or c.cx >= 0.78 * w)
        if near_margin and (same_row >= 1 or same_col >= 1):
            bubble_indices.append(i)

    for bi in bubble_indices:
        circles[bi].semantic = ANNOTATION_CLASS

    # Cluster bubble X and Y axes
    bubble_xs: List[float] = []
    bubble_ys: List[float] = []
    for bi in bubble_indices:
        c = circles[bi]
        # Determine whether bubble belongs to a top/bottom row (vertical grid line) or left/right col (horizontal grid)
        row_peers = sum(1 for bj in bubble_indices if abs(circles[bj].cy - c.cy) <= 8.0)
        col_peers = sum(1 for bj in bubble_indices if abs(circles[bj].cx - c.cx) <= 8.0)
        if row_peers >= col_peers and (c.cy <= 0.30 * h or c.cy >= 0.70 * h):
            bubble_xs.append(c.cx)
        elif col_peers >= row_peers and (c.cx <= 0.30 * w or c.cx >= 0.70 * w):
            bubble_ys.append(c.cy)
        else:
            # Check which direction a line emanates from the circle perimeter
            for i, ln in enumerate(lines):
                if i in locked:
                    continue
                if _is_vertical(ln) and abs(0.5 * (ln.x1 + ln.x2) - c.cx) <= 5.0:
                    if min(abs(ln.y1 - c.cy), abs(ln.y2 - c.cy)) <= c.r + 12.0:
                        bubble_xs.append(c.cx)
                        break
                if _is_horizontal(ln) and abs(0.5 * (ln.y1 + ln.y2) - c.cy) <= 5.0:
                    if min(abs(ln.x1 - c.cx), abs(ln.x2 - c.cx)) <= c.r + 12.0:
                        bubble_ys.append(c.cy)
                        break

    def _dedup_coords(vals: List[float], tol: float = 8.0) -> List[float]:
        if not vals:
            return []
        vals_s = sorted(vals)
        out = [vals_s[0]]
        for v in vals_s[1:]:
            if v - out[-1] > tol:
                out.append(v)
            else:
                out[-1] = 0.5 * (out[-1] + v)
        return out

    grid_xs = _dedup_coords(bubble_xs)
    grid_ys = _dedup_coords(bubble_ys)

    # Tag lines aligned with bubble grid_xs and grid_ys (both continuous AND dash-dot segments!)
    # Use tight 2.2px alignment tolerance so parallel window glazing lines (2.5-3.5px away) are never stolen.
    for gx in grid_xs:
        aligned = [
            i for i, ln in enumerate(lines)
            if i not in locked
            and not ln.from_solid
            and _is_vertical(ln)
            and abs(0.5 * (ln.x1 + ln.x2) - gx) <= 2.2
        ]
        if not aligned:
            continue
        ymin = min(min(lines[i].y1, lines[i].y2) for i in aligned)
        ymax = max(max(lines[i].y1, lines[i].y2) for i in aligned)
        if (ymax - ymin) >= 0.25 * h:
            for i in aligned:
                lines[i].semantic = "grid"
                lines[i].is_dashed_part = len(aligned) >= 3

    for gy in grid_ys:
        aligned = [
            i for i, ln in enumerate(lines)
            if i not in locked
            and not ln.from_solid
            and _is_horizontal(ln)
            and abs(0.5 * (ln.y1 + ln.y2) - gy) <= 2.2
        ]
        if not aligned:
            continue
        xmin = min(min(lines[i].x1, lines[i].x2) for i in aligned)
        xmax = max(max(lines[i].x1, lines[i].x2) for i in aligned)
        if (xmax - xmin) >= 0.25 * w:
            for i in aligned:
                lines[i].semantic = "grid"
                lines[i].is_dashed_part = len(aligned) >= 3

    return (grid_xs, grid_ys)


def _tag_doors(
    lines: List[LinePrim],
    arcs: List[ArcPrim],
    locked: Set[int],
) -> None:
    """Classify single_leaf_door, double_leaf_door, and unequal_leaf_double_door."""
    # Match quarter-circle arcs with their radial door-leaf line
    matched: List[Tuple[int, int, float, float, float, Tuple[float, float], Tuple[float, float]]] = []
    # (arc_idx, line_idx, cx, cy, r, hinge_pt, tip_pt)
    used_lines: Set[int] = set()

    for ai, arc in enumerate(arcs):
        if arc.semantic is not None:
            continue
        cx, cy, r, _, delta = arc.center_params()
        sw_deg = abs(math.degrees(delta))
        if not (45.0 <= sw_deg <= 125.0) or not (14.0 <= r <= 190.0):
            continue

        best_li = None
        best_err = 999.0
        best_tip = (arc.x2, arc.y2)
        best_split_tail: Optional[Tuple[float, float, float, float]] = None

        for li, ln in enumerate(lines):
            if li in locked or li in used_lines or ln.semantic is not None:
                continue
            L = ln.length
            # Allow slightly longer segment if door leaf collinearly merged with a wall jamb cap (~10..24px)
            if not (0.65 * r <= L <= max(1.45 * r, r + 28.0)):
                continue
            # Check if segment passes through hinge (cx, cy) and has one endpoint near arc endpoint
            dh_seg = _point_to_seg_dist(cx, cy, ln)
            if dh_seg > max(7.5, 0.18 * r):
                continue
            for p_leaf, p_other in (
                ((ln.x2, ln.y2), (ln.x1, ln.y1)),
                ((ln.x1, ln.y1), (ln.x2, ln.y2)),
            ):
                d_end1 = math.hypot(p_leaf[0] - arc.x1, p_leaf[1] - arc.y1)
                d_end2 = math.hypot(p_leaf[0] - arc.x2, p_leaf[1] - arc.y2)
                d_leaf = min(d_end1, d_end2)
                if d_leaf > max(9.0, 0.22 * r):
                    continue
                # Verify distance from hinge (cx, cy) to leaf tip ~= r
                leaf_len = math.hypot(p_leaf[0] - cx, p_leaf[1] - cy)
                if not (0.72 * r <= leaf_len <= 1.28 * r):
                    continue
                err = dh_seg + d_leaf
                if err < best_err:
                    best_err = err
                    best_li = li
                    best_tip = (arc.x2, arc.y2) if d_end1 < d_end2 else (arc.x1, arc.y1)
                    # If segment extends past hinge into a wall cap, record split coordinates
                    tail_len = math.hypot(p_other[0] - cx, p_other[1] - cy)
                    if tail_len > 6.0:
                        best_split_tail = (p_leaf[0], p_leaf[1], p_other[0], p_other[1])
                    else:
                        best_split_tail = None

        if best_li is not None:
            if best_split_tail is not None:
                # Split collinearly merged wall-jamb tail cleanly at hinge (cx, cy)
                lx, ly, ox, oy = best_split_tail
                ln_ref = lines[best_li]
                ln_ref.x1, ln_ref.y1 = cx, cy
                ln_ref.x2, ln_ref.y2 = lx, ly
                lines.append(LinePrim(cx, cy, ox, oy, semantic=None, stroke_width=ln_ref.stroke_width))
            used_lines.add(best_li)
            matched.append((ai, best_li, cx, cy, r, (cx, cy), best_tip))

    # Pair double doors & unequal-leaf double doors
    paired = [False] * len(matched)
    for i in range(len(matched)):
        if paired[i]:
            continue
        ai, li, cxi, cyi, ri, _, tipi = matched[i]
        best_j = None
        best_d = 999.0
        for j in range(i + 1, len(matched)):
            if paired[j]:
                continue
            aj, lj, cxj, cyj, rj, _, tipj = matched[j]
            # Double door tips meet near each other AND hinge-to-hinge distance ~= ri + rj
            d_tips = math.hypot(tipi[0] - tipj[0], tipi[1] - tipj[1])
            d_hinges = math.hypot(cxi - cxj, cyi - cyj)
            r_sum = ri + rj
            if abs(d_hinges - r_sum) <= max(16.0, 0.24 * r_sum) and (
                d_tips <= max(24.0, 0.45 * max(ri, rj))
                or (abs(cxi - cxj) <= 8.0 or abs(cyi - cyj) <= 8.0)
            ):
                if d_tips < best_d:
                    best_d = d_tips
                    best_j = j

        if best_j is not None:
            paired[i] = True
            paired[best_j] = True
            aj, lj, _, _, rj, _, _ = matched[best_j]
            rel_diff = abs(ri - rj) / max(ri, rj)
            cls = "double_leaf_door" if rel_diff <= 0.16 else "unequal_leaf_double_door"
            arcs[ai].semantic = cls
            lines[li].semantic = cls
            arcs[aj].semantic = cls
            lines[lj].semantic = cls
        else:
            paired[i] = True
            arcs[ai].semantic = "single_leaf_door"
            lines[li].semantic = "single_leaf_door"


def _tag_columns_foundations_piles(
    lines: List[LinePrim],
    circles: List[CirclePrim],
    texts: List[TextPrim],
    locked: Set[int],
    grid_xs: List[float],
    grid_ys: List[float],
    ctx: InstructionContext,
) -> List[Tuple[float, float, float, float]]:
    """Classify concrete_column, foundation, and pile primitives.

    Returns list of detected column bounding boxes (xmin, ymin, xmax, ymax).
    """
    rects = _find_closed_orthogonal_rectangles(lines, min_side=10.0, max_side=280.0, corner_tol=6.0)
    col_boxes: List[Tuple[float, float, float, float]] = []

    col_text_re = re.compile(r"^(KZ|GZ|QZ|AZ|Z)\d*", re.IGNORECASE)
    col_text_pts = []
    for t in texts:
        if col_text_re.match(t.text.strip()):
            if t.bbox:
                col_text_pts.append((0.5 * (t.bbox[0] + t.bbox[2]), 0.5 * (t.bbox[1] + t.bbox[3])))
            else:
                col_text_pts.append((t.x, t.y))

    # Pass 1: Detect compact concrete_column rectangles
    for xmin, ymin, xmax, ymax, edge_idxs in rects:
        if any(i in locked or lines[i].semantic is not None for i in edge_idxs):
            continue
        rw = xmax - xmin
        rh = ymax - ymin
        if max(rw, rh) > 78.0:
            continue
        aspect = max(rw, rh) / max(1.0, min(rw, rh))
        if aspect > 2.6:
            continue

        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        is_solid = all(lines[i].from_solid for i in edge_idxs)
        on_grid = (
            any(abs(cx - gx) <= max(14.0, 0.55 * rw) for gx in grid_xs)
            and any(abs(cy - gy) <= max(14.0, 0.55 * rh) for gy in grid_ys)
        )
        near_col_txt = any(math.hypot(cx - tx, cy - ty) <= 60.0 for tx, ty in col_text_pts)

        if is_solid or on_grid or near_col_txt:
            for i in edge_idxs:
                lines[i].semantic = "concrete_column"
            col_boxes.append((xmin, ymin, xmax, ymax))

    # Pass 1b: Grid-intersection column detector (handles hollow columns whose edges are split by crossing walls/grid!)
    for gx in grid_xs:
        for gy in grid_ys:
            if any(cb[0] - 8 <= gx <= cb[2] + 8 and cb[1] - 8 <= gy <= cb[3] + 8 for cb in col_boxes):
                continue
            # Look for short H edges above & below gy within [10, 36]px, and V edges left & right of gx within [10, 36]px
            top_e, bot_e, left_e, right_e = [], [], [], []
            for i, ln in enumerate(lines):
                if i in locked or ln.semantic is not None:
                    continue
                if ln.length > 52.0:
                    continue
                if _is_horizontal(ln):
                    ym = 0.5 * (ln.y1 + ln.y2)
                    xlo, xhi = min(ln.x1, ln.x2), max(ln.x1, ln.x2)
                    if xlo >= gx - 42.0 and xhi <= gx + 42.0:
                        if 10.0 <= gy - ym <= 36.0:
                            top_e.append((i, ym, xlo, xhi))
                        elif 10.0 <= ym - gy <= 36.0:
                            bot_e.append((i, ym, xlo, xhi))
                elif _is_vertical(ln):
                    xm = 0.5 * (ln.x1 + ln.x2)
                    ylo, yhi = min(ln.y1, ln.y2), max(ln.y1, ln.y2)
                    if ylo >= gy - 42.0 and yhi <= gy + 42.0:
                        if 10.0 <= gx - xm <= 36.0:
                            left_e.append((i, xm, ylo, yhi))
                        elif 10.0 <= xm - gx <= 36.0:
                            right_e.append((i, xm, ylo, yhi))

            # Verify symmetric column perimeter around (gx, gy) (at least 3 of 4 sides present)
            sides_present = sum(1 for arr in (top_e, bot_e, left_e, right_e) if arr)
            if sides_present >= 3:
                # Estimate symmetric half-size from detected edges
                ys_top = [e[1] for e in top_e]
                ys_bot = [e[1] for e in bot_e]
                xs_left = [e[1] for e in left_e]
                xs_right = [e[1] for e in right_e]
                hy = float(np.median([gy - y for y in ys_top] + [y - gy for y in ys_bot])) if (ys_top or ys_bot) else 16.0
                hx = float(np.median([gx - x for x in xs_left] + [x - gx for x in xs_right])) if (xs_left or xs_right) else hy
                if 10.0 <= hx <= 36.0 and 10.0 <= hy <= 36.0 and max(hx, hy) / max(1.0, min(hx, hy)) <= 2.2:
                    c_edges = []
                    for i, ym, xlo, xhi in top_e:
                        if abs((gy - ym) - hy) <= 4.5 and xlo >= gx - hx - 5.0 and xhi <= gx + hx + 5.0:
                            c_edges.append(i)
                    for i, ym, xlo, xhi in bot_e:
                        if abs((ym - gy) - hy) <= 4.5 and xlo >= gx - hx - 5.0 and xhi <= gx + hx + 5.0:
                            c_edges.append(i)
                    for i, xm, ylo, yhi in left_e:
                        if abs((gx - xm) - hx) <= 4.5 and ylo >= gy - hy - 5.0 and yhi <= gy + hy + 5.0:
                            c_edges.append(i)
                    for i, xm, ylo, yhi in right_e:
                        if abs((xm - gx) - hx) <= 4.5 and ylo >= gy - hy - 5.0 and yhi <= gy + hy + 5.0:
                            c_edges.append(i)
                    if len(c_edges) >= 3:
                        for i in c_edges:
                            lines[i].semantic = "concrete_column"
                        col_boxes.append((gx - hx, gy - hy, gx + hx, gy + hy))

    # Pass 2: Detect foundation (stepped / pile-cap rectangles enclosing a column or pile circles)
    foundation_boxes: List[Tuple[float, float, float, float]] = []
    for xmin, ymin, xmax, ymax, edge_idxs in rects:
        if any(i in locked or lines[i].semantic is not None for i in edge_idxs):
            continue
        rw = xmax - xmin
        rh = ymax - ymin
        if min(rw, rh) < 42.0 or max(rw, rh) > 260.0:
            continue
        aspect = max(rw, rh) / max(1.0, min(rw, rh))
        if aspect > 2.6:
            continue

        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)

        # Check if this rectangle strictly encloses a detected column
        enclosed_cols = [
            cb for cb in col_boxes
            if cb[0] > xmin + 4.0 and cb[2] < xmax - 4.0 and cb[1] > ymin + 4.0 and cb[3] < ymax - 4.0
        ]
        # Check if it encloses >= 2 small unlabeled circles (piles)
        enclosed_piles = [
            ci for ci, c in enumerate(circles)
            if c.semantic is None
            and 4.5 <= c.r <= 24.0
            and xmin + c.r * 0.5 <= c.cx <= xmax - c.r * 0.5
            and ymin + c.r * 0.5 <= c.cy <= ymax - c.r * 0.5
        ]
        # Check diagonal sloped footing ridges connecting inner column corners to outer corners
        diag_ridges = []
        if enclosed_cols:
            cxmin, cymin, cxmax, cymax = enclosed_cols[0]
            outer_corners = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
            inner_corners = [(cxmin, cymin), (cxmax, cymin), (cxmax, cymax), (cxmin, cymax)]
            for i, ln in enumerate(lines):
                if i in locked or ln.semantic is not None or _is_horizontal(ln) or _is_vertical(ln):
                    continue
                for oc, ic in zip(outer_corners, inner_corners):
                    d1 = math.hypot(ln.x1 - oc[0], ln.y1 - oc[1]) + math.hypot(ln.x2 - ic[0], ln.y2 - ic[1])
                    d2 = math.hypot(ln.x2 - oc[0], ln.y2 - oc[1]) + math.hypot(ln.x1 - ic[0], ln.y1 - ic[1])
                    if min(d1, d2) <= 14.0:
                        diag_ridges.append(i)
                        break

        is_foundation = (
            (len(enclosed_cols) >= 1 and (len(enclosed_piles) >= 2 or len(diag_ridges) >= 2 or ctx.drawing_type == "foundation_plan"))
            or len(enclosed_piles) >= 3
        )
        if is_foundation:
            for i in edge_idxs:
                lines[i].semantic = "foundation"
            for i in diag_ridges:
                lines[i].semantic = "foundation"
            for ci in enclosed_piles:
                circles[ci].semantic = "pile"
            foundation_boxes.append((xmin, ymin, xmax, ymax))

    return col_boxes


def _tag_elevator_shafts(
    lines: List[LinePrim],
    locked: Set[int],
) -> None:
    """Detect elevator shafts: closed rectangle with an internal corner-to-corner diagonal X."""
    rects = _find_closed_orthogonal_rectangles(lines, min_side=38.0, max_side=280.0, corner_tol=7.0)
    for xmin, ymin, xmax, ymax, edge_idxs in rects:
        if any(i in locked for i in edge_idxs):
            continue
        rw = xmax - xmin
        rh = ymax - ymin
        if max(rw, rh) / max(1.0, min(rw, rh)) > 2.3:
            continue

        # Look for two opposite-corner diagonals spanning inside this box
        diag1_idx = None
        diag2_idx = None
        tol = max(12.0, 0.14 * min(rw, rh))
        for i, ln in enumerate(lines):
            if i in locked or ln.semantic is not None:
                continue
            if _is_horizontal(ln) or _is_vertical(ln):
                continue
            # TL -> BR
            d_tl_br = min(
                math.hypot(ln.x1 - xmin, ln.y1 - ymin) + math.hypot(ln.x2 - xmax, ln.y2 - ymax),
                math.hypot(ln.x2 - xmin, ln.y2 - ymin) + math.hypot(ln.x1 - xmax, ln.y1 - ymax),
            )
            # TR -> BL
            d_tr_bl = min(
                math.hypot(ln.x1 - xmax, ln.y1 - ymin) + math.hypot(ln.x2 - xmin, ln.y2 - ymax),
                math.hypot(ln.x2 - xmax, ln.y2 - ymin) + math.hypot(ln.x1 - xmin, ln.y1 - ymax),
            )
            if d_tl_br <= tol:
                diag1_idx = i
            elif d_tr_bl <= tol:
                diag2_idx = i

        if diag1_idx is not None and diag2_idx is not None:
            lines[diag1_idx].semantic = "elevator"
            lines[diag2_idx].semantic = "elevator"
            for i in edge_idxs:
                if lines[i].semantic is None:
                    lines[i].semantic = "elevator"


def _tag_stairs(
    lines: List[LinePrim],
    locked: Set[int],
) -> None:
    """Detect stair flights: >= 5 parallel, equal-length, uniformly-spaced step tread lines."""
    # Check both vertical-tread (horizontal flight) and horizontal-tread (vertical flight) stairs
    for orient in ("v_treads", "h_treads"):
        cands = []
        for i, ln in enumerate(lines):
            if i in locked or ln.semantic is not None or ln.from_solid:
                continue
            L = ln.length
            if not (24.0 <= L <= 220.0):
                continue
            if orient == "v_treads" and _is_vertical(ln):
                cands.append((i, 0.5 * (ln.x1 + ln.x2), min(ln.y1, ln.y2), max(ln.y1, ln.y2)))
            elif orient == "h_treads" and _is_horizontal(ln):
                cands.append((i, 0.5 * (ln.y1 + ln.y2), min(ln.x1, ln.x2), max(ln.x1, ln.x2)))

        if len(cands) < 5:
            continue

        # Group by shared transverse span [s1, s2]
        used = [False] * len(cands)
        for a in range(len(cands)):
            if used[a]:
                continue
            _, _, s1a, s2a = cands[a]
            group = [a]
            for b in range(a + 1, len(cands)):
                if used[b]:
                    continue
                _, _, s1b, s2b = cands[b]
                if abs(s1a - s1b) <= 8.0 and abs(s2a - s2b) <= 8.0:
                    group.append(b)
            if len(group) < 5:
                continue

            # Sort along flight axis and check uniform step pitch in [6, 28]px
            group.sort(key=lambda idx: cands[idx][1])
            coords = [cands[idx][1] for idx in group]
            # Extract longest contiguous run with near-constant pitch
            run = [group[0]]
            best_run: List[int] = []
            for k in range(1, len(group)):
                gap = coords[k] - coords[k - 1]
                if 6.0 <= gap <= 28.0:
                    if len(run) >= 2:
                        prev_gap = coords[k - 1] - coords[k - 2]
                        if abs(gap - prev_gap) <= max(4.0, 0.30 * prev_gap):
                            run.append(group[k])
                        else:
                            if len(run) > len(best_run):
                                best_run = list(run)
                            run = [group[k - 1], group[k]]
                    else:
                        run.append(group[k])
                else:
                    if len(run) > len(best_run):
                        best_run = list(run)
                    run = [group[k]]
            if len(run) > len(best_run):
                best_run = list(run)

            if len(best_run) >= 5:
                tread_line_idxs = [cands[idx][0] for idx in best_run]
                for idx in best_run:
                    used[idx] = True
                for li in tread_line_idxs:
                    lines[li].semantic = "stairs"

                # Tag bounding stringer rails & central direction line/arrow strictly bounding this stair run
                p_min = cands[best_run[0]][1]
                p_max = cands[best_run[-1]][1]
                s_min = float(np.median([cands[idx][2] for idx in best_run]))
                s_max = float(np.median([cands[idx][3] for idx in best_run]))
                s_mid = 0.5 * (s_min + s_max)

                for li, ln in enumerate(lines):
                    if li in locked or ln.semantic is not None:
                        continue
                    if orient == "v_treads":
                        xlo, xhi = min(ln.x1, ln.x2), max(ln.x1, ln.x2)
                        ylo, yhi = min(ln.y1, ln.y2), max(ln.y1, ln.y2)
                        if _is_horizontal(ln) and xlo >= p_min - 12.0 and xhi <= p_max + 12.0 and (xhi - xlo) >= 0.65 * (p_max - p_min):
                            ym = 0.5 * (ylo + yhi)
                            if abs(ym - s_min) <= 6.0 or abs(ym - s_max) <= 6.0 or abs(ym - s_mid) <= 12.0:
                                ln.semantic = "stairs"
                        elif ln.length <= 25.0 and p_min - 8 <= xlo and xhi <= p_max + 8 and s_min <= ylo and yhi <= s_max:
                            # Stair arrow head segments
                            ln.semantic = "stairs"
                    else:
                        xlo, xhi = min(ln.x1, ln.x2), max(ln.x1, ln.x2)
                        ylo, yhi = min(ln.y1, ln.y2), max(ln.y1, ln.y2)
                        if _is_vertical(ln) and ylo >= p_min - 12.0 and yhi <= p_max + 12.0 and (yhi - ylo) >= 0.65 * (p_max - p_min):
                            xm = 0.5 * (xlo + xhi)
                            if abs(xm - s_min) <= 6.0 or abs(xm - s_max) <= 6.0 or abs(xm - s_mid) <= 12.0:
                                ln.semantic = "stairs"
                        elif ln.length <= 25.0 and p_min - 8 <= ylo and yhi <= p_max + 8 and s_min <= xlo and xhi <= s_max:
                            ln.semantic = "stairs"


def _tag_parking_spaces(
    lines: List[LinePrim],
    texts: List[TextPrim],
    locked: Set[int],
    ctx: InstructionContext,
) -> None:
    """Detect rows of rectangular parking_space bays."""
    rects = _find_closed_orthogonal_rectangles(lines, min_side=36.0, max_side=240.0, corner_tol=7.0)
    cand_bays = []
    for rect in rects:
        xmin, ymin, xmax, ymax, edge_idxs = rect
        if any(i in locked or lines[i].semantic is not None for i in edge_idxs):
            continue
        rw, rh = xmax - xmin, ymax - ymin
        short_s, long_s = min(rw, rh), max(rw, rh)
        aspect = long_s / max(1.0, short_s)
        if 38.0 <= short_s <= 115.0 and 80.0 <= long_s <= 240.0 and 1.65 <= aspect <= 2.85:
            cand_bays.append(rect)

    if not cand_bays:
        return

    # Require either >= 2 adjacent bays of identical dimensions OR explicit 'P' text inside bay OR garage_plan hint
    p_pts = []
    for t in texts:
        if t.text.strip().upper() in ("P", "P1", "P2", "P3", "P4", "PARK"):
            if t.bbox:
                p_pts.append((0.5 * (t.bbox[0] + t.bbox[2]), 0.5 * (t.bbox[1] + t.bbox[3])))
            else:
                p_pts.append((t.x, t.y))

    for i, (xmin, ymin, xmax, ymax, edge_idxs) in enumerate(cand_bays):
        rw, rh = xmax - xmin, ymax - ymin
        has_p = any(xmin <= px <= xmax and ymin <= py <= ymax for px, py in p_pts)
        adj_peers = 0
        for j, (oxmin, oymin, oxmax, oymax, _) in enumerate(cand_bays):
            if i == j:
                continue
            orw, orh = oxmax - oxmin, oymax - oymin
            if abs(rw - orw) <= 10.0 and abs(rh - orh) <= 10.0:
                # Side-by-side horizontally or vertically
                if (abs(ymin - oymin) <= 8.0 and (abs(xmax - oxmin) <= 14.0 or abs(oxmax - xmin) <= 14.0)) or (
                    abs(xmin - oxmin) <= 8.0 and (abs(ymax - oymin) <= 14.0 or abs(oymax - ymin) <= 14.0)
                ):
                    adj_peers += 1
        if has_p or adj_peers >= 1 or ctx.drawing_type == "garage_plan":
            for ei in edge_idxs:
                lines[ei].semantic = "parking_space"


def _tag_dimension_annotations(
    lines: List[LinePrim],
    texts: List[TextPrim],
    locked: Set[int],
    w: int,
    h: int,
) -> None:
    """Detect CAD dimension lines, extension lines, and 45-deg tick marks (`annotation`)."""
    dim_num_re = re.compile(r"^\d{3,5}$|^[+-±]?\d+\.\d{2,3}$")
    dim_texts = []
    for t in texts:
        if dim_num_re.match(t.text.strip()):
            if t.bbox:
                cx = 0.5 * (t.bbox[0] + t.bbox[2])
                cy = 0.5 * (t.bbox[1] + t.bbox[3])
            else:
                cx, cy = t.x, t.y - 0.35 * t.font_size
            dim_texts.append((cx, cy, abs(t.angle_deg) > 45.0))

    # Pre-identify short 45-deg / 135-deg architectural dimension tick marks
    diag_ticks = [
        i for i, ln in enumerate(lines)
        if i not in locked
        and ln.semantic is None
        and 6.0 <= ln.length <= 22.0
        and (abs(ln.angle_deg - 45.0) <= 18.0 or abs(ln.angle_deg - 135.0) <= 18.0)
    ]

    dim_line_idxs: List[int] = []
    for i, ln in enumerate(lines):
        if i in locked or ln.semantic is not None or ln.from_solid:
            continue
        if ln.length < 30.0:
            continue
        is_h = _is_horizontal(ln)
        is_v = _is_vertical(ln)
        if not (is_h or is_v):
            continue
        # Cue 1: Dimension numbers sitting immediately alongside this line (within 26px perpendicular)
        near_nums = 0
        for tx, ty, is_vert_txt in dim_texts:
            if is_h and not is_vert_txt:
                xlo, xhi = min(ln.x1, ln.x2), max(ln.x1, ln.x2)
                ym = 0.5 * (ln.y1 + ln.y2)
                if xlo - 10.0 <= tx <= xhi + 10.0 and 3.0 <= abs(ty - ym) <= 26.0:
                    near_nums += 1
            elif is_v and is_vert_txt:
                ylo, yhi = min(ln.y1, ln.y2), max(ln.y1, ln.y2)
                xm = 0.5 * (ln.x1 + ln.x2)
                if ylo - 10.0 <= ty <= yhi + 10.0 and 3.0 <= abs(tx - xm) <= 26.0:
                    near_nums += 1

        # Cue 2: >= 2 architectural 45-deg tick marks crossing this line (robust even if OCR misses a number!)
        near_ticks = sum(
            1 for ti in diag_ticks if _point_to_seg_dist(*lines[ti].midpoint, ln) <= 4.0
        )

        if near_nums >= 1 or near_ticks >= 2:
            # Make sure it's a single thin dimension line (not part of a thick double-line wall!)
            # Check that it does NOT have a parallel same-length twin within 6..32px with matching endpoints
            has_wall_twin = False
            for j, oln in enumerate(lines):
                if j == i or j in locked or oln.semantic is not None:
                    continue
                if is_h and _is_horizontal(oln):
                    sep = abs(0.5 * (ln.y1 + ln.y2) - 0.5 * (oln.y1 + oln.y2))
                    if 6.0 <= sep <= 30.0:
                        ov = min(max(ln.x1, ln.x2), max(oln.x1, oln.x2)) - max(min(ln.x1, ln.x2), min(oln.x1, oln.x2))
                        if ov >= 0.65 * min(ln.length, oln.length):
                            has_wall_twin = True
                            break
                elif is_v and _is_vertical(oln):
                    sep = abs(0.5 * (ln.x1 + ln.x2) - 0.5 * (oln.x1 + oln.x2))
                    if 6.0 <= sep <= 30.0:
                        ov = min(max(ln.y1, ln.y2), max(oln.y1, oln.y2)) - max(min(ln.y1, ln.y2), min(oln.y1, oln.y2))
                        if ov >= 0.65 * min(ln.length, oln.length):
                            has_wall_twin = True
                            break
            if not has_wall_twin:
                ln.semantic = ANNOTATION_CLASS
                dim_line_idxs.append(i)

    # Tag short 45-deg tick marks and short perpendicular extension lines touching dimension lines
    for i, ln in enumerate(lines):
        if i in locked or ln.semantic is not None:
            continue
        if ln.length <= 22.0:
            mx, my = ln.midpoint
            if any(_point_to_seg_dist(mx, my, lines[di]) <= 4.5 for di in dim_line_idxs):
                ln.semantic = ANNOTATION_CLASS
        elif ln.length <= 65.0 and (_is_horizontal(ln) or _is_vertical(ln)):
            # Perpendicular extension line crossing or ending at a dimension line
            for di in dim_line_idxs:
                dln = lines[di]
                if (_is_horizontal(ln) and _is_vertical(dln)) or (_is_vertical(ln) and _is_horizontal(dln)):
                    if (
                        _point_to_seg_dist(ln.x1, ln.y1, dln) <= 6.0
                        or _point_to_seg_dist(ln.x2, ln.y2, dln) <= 6.0
                        or _point_to_seg_dist(*ln.midpoint, dln) <= 6.0
                    ):
                        ln.semantic = ANNOTATION_CLASS
                        break


def _tag_glass_windows(
    lines: List[LinePrim],
    locked: Set[int],
) -> None:
    """Detect windows & curtain walls (`glass`): 3-4 parallel lines OR 2 inner glazing lines inside a wall pair."""
    n = len(lines)
    unlabeled = [
        i for i in range(n)
        if i not in locked and lines[i].semantic is None and not lines[i].from_solid and lines[i].length >= 22.0
    ]

    visited: Set[int] = set()
    # Track detected window strips (ang, ux, uy, nx, ny, ta1, ta2, rho_lo, rho_hi) to split enclosing wall lines
    window_strips: List[Tuple[float, float, float, float, float, float, float, float, float]] = []

    for a in unlabeled:
        if a in visited:
            continue
        la = lines[a]
        ang = la.angle_rad
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        ta1 = la.x1 * ux + la.y1 * uy
        ta2 = la.x2 * ux + la.y2 * uy
        if ta1 > ta2:
            ta1, ta2 = ta2, ta1
        rho_a = 0.5 * ((la.x1 + la.x2) * nx + (la.y1 + la.y2) * ny)

        # Equal-span parallel lines within 28px
        cluster = [(a, rho_a)]
        for b in unlabeled:
            if b == a or b in visited:
                continue
            lb = lines[b]
            da = abs(ang - lb.angle_rad)
            da = min(da, math.pi - da)
            if da > math.radians(2.5):
                continue
            tb1 = lb.x1 * ux + lb.y1 * uy
            tb2 = lb.x2 * ux + lb.y2 * uy
            if tb1 > tb2:
                tb1, tb2 = tb2, tb1
            if abs(tb1 - ta1) <= 9.0 and abs(tb2 - ta2) <= 9.0:
                rho_b = 0.5 * ((lb.x1 + lb.x2) * nx + (lb.y1 + lb.y2) * ny)
                if abs(rho_b - rho_a) <= 28.0:
                    cluster.append((b, rho_b))

        # Case A: 3-5 equal-span parallel lines (standalone window / curtain wall)
        if 3 <= len(cluster) <= 5:
            cluster.sort(key=lambda item: item[1])
            total_span = cluster[-1][1] - cluster[0][1]
            gaps = [cluster[k + 1][1] - cluster[k][1] for k in range(len(cluster) - 1)]
            if 5.0 <= total_span <= 28.0 and min(gaps) >= 1.8 and max(gaps) <= 14.0:
                if (ta2 - ta1) >= max(24.0, 1.5 * total_span):
                    for idx, _ in cluster:
                        lines[idx].semantic = "glass"
                        visited.add(idx)
                    window_strips.append((ang, ux, uy, nx, ny, ta1, ta2, cluster[0][1], cluster[-1][1]))
                    continue

        # Case B: 2 closely-spaced inner glazing lines (gap 2.5..8.5px) sandwiched between 2 longer parallel wall lines!
        if len(cluster) == 2:
            cluster.sort(key=lambda item: item[1])
            inner_gap = cluster[1][1] - cluster[0][1]
            if 2.5 <= inner_gap <= 8.5 and (ta2 - ta1) >= 24.0:
                mid_rho = 0.5 * (cluster[0][1] + cluster[1][1])
                outer_lo = None
                outer_hi = None
                for k, lk in enumerate(lines):
                    if k in locked or k in visited or lk.semantic not in (None, "wall"):
                        continue
                    da = abs(ang - lk.angle_rad)
                    da = min(da, math.pi - da)
                    if da > math.radians(2.5):
                        continue
                    tk1 = lk.x1 * ux + lk.y1 * uy
                    tk2 = lk.x2 * ux + lk.y2 * uy
                    if tk1 > tk2:
                        tk1, tk2 = tk2, tk1
                    if tk1 <= ta1 + 8.0 and tk2 >= ta2 - 8.0:
                        rk = 0.5 * ((lk.x1 + lk.x2) * nx + (lk.y1 + lk.y2) * ny)
                        d_lo = mid_rho - rk
                        d_hi = rk - mid_rho
                        if 4.5 <= d_lo <= 16.0:
                            outer_lo = (k, rk) if outer_lo is None or d_lo < (mid_rho - outer_lo[1]) else outer_lo
                        if 4.5 <= d_hi <= 16.0:
                            outer_hi = (k, rk) if outer_hi is None or d_hi < (outer_hi[1] - mid_rho) else outer_hi

                if outer_lo is not None and outer_hi is not None:
                    for idx, _ in cluster:
                        lines[idx].semantic = "glass"
                        visited.add(idx)
                    window_strips.append((ang, ux, uy, nx, ny, ta1, ta2, outer_lo[1], outer_hi[1]))
                    continue

        # Case C: Single glazing line sandwiched between 2 outer wall lines alongside a centerline `grid` line
        # (occurs in real CAD when a thin window glazing line is within 2.5px of an axis grid line!)
        if len(cluster) == 1 and (ta2 - ta1) >= 28.0:
            # Verify a parallel `grid` line sits within 2.0..6.5px AND outer wall faces bracket both sides
            near_grid_rho = None
            for k, lk in enumerate(lines):
                if lk.semantic != "grid":
                    continue
                da = abs(ang - lk.angle_rad)
                da = min(da, math.pi - da)
                if da > math.radians(2.5):
                    continue
                tk1 = lk.x1 * ux + lk.y1 * uy
                tk2 = lk.x2 * ux + lk.y2 * uy
                if tk1 > tk2:
                    tk1, tk2 = tk2, tk1
                if tk1 <= ta1 + 8.0 and tk2 >= ta2 - 8.0:
                    rk = 0.5 * ((lk.x1 + lk.x2) * nx + (lk.y1 + lk.y2) * ny)
                    if 1.8 <= abs(rk - rho_a) <= 6.5:
                        near_grid_rho = rk
                        break
            if near_grid_rho is not None:
                mid_rho = near_grid_rho
                outer_lo = None
                outer_hi = None
                for k, lk in enumerate(lines):
                    if k in locked or k in visited or lk.semantic not in (None, "wall"):
                        continue
                    da = abs(ang - lk.angle_rad)
                    da = min(da, math.pi - da)
                    if da > math.radians(2.5):
                        continue
                    tk1 = lk.x1 * ux + lk.y1 * uy
                    tk2 = lk.x2 * ux + lk.y2 * uy
                    if tk1 > tk2:
                        tk1, tk2 = tk2, tk1
                    if tk1 <= ta1 + 8.0 and tk2 >= ta2 - 8.0:
                        rk = 0.5 * ((lk.x1 + lk.x2) * nx + (lk.y1 + lk.y2) * ny)
                        d_lo = mid_rho - rk
                        d_hi = rk - mid_rho
                        if 5.0 <= d_lo <= 16.0:
                            outer_lo = (k, rk) if outer_lo is None or d_lo < (mid_rho - outer_lo[1]) else outer_lo
                        if 5.0 <= d_hi <= 16.0:
                            outer_hi = (k, rk) if outer_hi is None or d_hi < (outer_hi[1] - mid_rho) else outer_hi
                if outer_lo is not None and outer_hi is not None:
                    # Require at least one perpendicular jamb cap near ta1 or ta2 to confirm true window opening
                    has_jamb = False
                    for j, lj in enumerate(lines):
                        if j in locked or lj.semantic is not None:
                            continue
                        if 4.0 <= lj.length <= (outer_hi[1] - outer_lo[1]) + 6.0:
                            da_p = abs(abs(lj.angle_rad - ang) - 0.5 * math.pi)
                            if da_p <= math.radians(8.0):
                                mx, my = lj.midpoint
                                tm = mx * ux + my * uy
                                rm = mx * nx + my * ny
                                if (abs(tm - ta1) <= 8.0 or abs(tm - ta2) <= 8.0) and (outer_lo[1] - 4.0 <= rm <= outer_hi[1] + 4.0):
                                    has_jamb = True
                                    break
                    if has_jamb:
                        lines[a].semantic = "glass"
                        visited.add(a)
                        window_strips.append((ang, ux, uy, nx, ny, ta1, ta2, outer_lo[1], outer_hi[1]))

    # Tag jamb end-caps AND split enclosing wall lines at window boundaries so sill segments are also tagged `glass`
    new_lines: List[LinePrim] = []
    for ang, ux, uy, nx, ny, ta1, ta2, rho_lo, rho_hi in window_strips:
        total_span = rho_hi - rho_lo
        for j, lj in enumerate(lines):
            if j in locked or lj.semantic is not None:
                continue
            if abs(lj.length - total_span) <= 6.5:
                da_p = abs(abs(lj.angle_rad - ang) - 0.5 * math.pi)
                if da_p <= math.radians(6.0):
                    mx, my = lj.midpoint
                    tm = mx * ux + my * uy
                    rm = mx * nx + my * ny
                    if (abs(tm - ta1) <= 7.0 or abs(tm - ta2) <= 7.0) and (rho_lo - 4.0 <= rm <= rho_hi + 4.0):
                        lj.semantic = "glass"

        # Split any long enclosing wall/unlabeled line passing along rho_lo or rho_hi across [ta1, ta2]
        for j in range(len(lines)):
            if j in locked or lines[j].semantic not in (None, "wall"):
                continue
            lj = lines[j]
            da = abs(ang - lj.angle_rad)
            da = min(da, math.pi - da)
            if da > math.radians(2.5):
                continue
            rj = 0.5 * ((lj.x1 + lj.x2) * nx + (lj.y1 + lj.y2) * ny)
            if abs(rj - rho_lo) > 2.5 and abs(rj - rho_hi) > 2.5:
                continue
            t1 = lj.x1 * ux + lj.y1 * uy
            t2 = lj.x2 * ux + lj.y2 * uy
            if t1 > t2:
                t1, t2 = t2, t1
            ov = min(t2, ta2) - max(t1, ta1)
            if ov >= 0.75 * (ta2 - ta1):
                if t1 >= ta1 - 8.0 and t2 <= ta2 + 8.0:
                    lj.semantic = "glass"
                else:
                    # Split lj into up to 3 segments: [t1, ta1], [ta1, ta2] (glass), [ta2, t2]
                    orig_sem = lj.semantic
                    sw = lj.stroke_width
                    s_lo = max(t1, ta1)
                    s_hi = min(t2, ta2)
                    # Replace lj in-place with the glass middle piece, append outer pieces
                    lj.x1 = ux * s_lo + nx * rj
                    lj.y1 = uy * s_lo + ny * rj
                    lj.x2 = ux * s_hi + nx * rj
                    lj.y2 = uy * s_hi + ny * rj
                    lj.semantic = "glass"
                    if s_lo - t1 >= 6.0:
                        new_lines.append(
                            LinePrim(
                                ux * t1 + nx * rj, uy * t1 + ny * rj,
                                ux * s_lo + nx * rj, uy * s_lo + ny * rj,
                                semantic=orig_sem, stroke_width=sw,
                            )
                        )
                    if t2 - s_hi >= 6.0:
                        new_lines.append(
                            LinePrim(
                                ux * s_hi + nx * rj, uy * s_hi + ny * rj,
                                ux * t2 + nx * rj, uy * t2 + ny * rj,
                                semantic=orig_sem, stroke_width=sw,
                            )
                        )
    if new_lines:
        lines.extend(new_lines)


def _tag_beams_rebar_and_walls(
    lines: List[LinePrim],
    texts: List[TextPrim],
    locked: Set[int],
    col_boxes: List[Tuple[float, float, float, float]],
    grid_xs: List[float],
    grid_ys: List[float],
    ctx: InstructionContext,
) -> None:
    """Classify parallel double-line walls (`wall`), structural beams (`concrete_beam`), and `rebar`."""
    beam_txt_re = re.compile(r"^(KL|WKL|L|LL|XL|ZL)\d*", re.IGNORECASE)
    rebar_txt_re = re.compile(r"(\d+[ΦφB]\d+|[Φφ]\d+@\d+)", re.IGNORECASE)

    beam_pts = []
    rebar_pts = []
    for t in texts:
        s = t.text.strip()
        pt = (0.5 * (t.bbox[0] + t.bbox[2]), 0.5 * (t.bbox[1] + t.bbox[3])) if t.bbox else (t.x, t.y)
        if beam_txt_re.match(s):
            beam_pts.append(pt)
        if rebar_txt_re.search(s):
            rebar_pts.append(pt)

    # First check rebar bars / heavy reinforcing lines on structural drawings near rebar text
    if rebar_pts and (ctx.discipline == "structure" or "rebar" in ctx.hinted_classes or len(rebar_pts) >= 1):
        for i, ln in enumerate(lines):
            if i in locked or ln.semantic is not None:
                continue
            # Thick or bold bar line immediately adjacent to rebar text callout
            if ln.length >= 40.0 and ln.stroke_width >= 2.2:
                if any(_point_to_seg_dist(rx, ry, ln) <= 34.0 for rx, ry in rebar_pts):
                    ln.semantic = "rebar"

    # Find parallel pairs of unlabeled lines with spacing in [6, 36]px
    n = len(lines)
    unlabeled = [i for i in range(n) if i not in locked and lines[i].semantic is None and lines[i].length >= 16.0]

    pair_tagged: Set[int] = set()
    for idx_a in range(len(unlabeled)):
        i = unlabeled[idx_a]
        li = lines[i]
        ang = li.angle_rad
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        ti1 = li.x1 * ux + li.y1 * uy
        ti2 = li.x2 * ux + li.y2 * uy
        if ti1 > ti2:
            ti1, ti2 = ti2, ti1
        rho_i = 0.5 * ((li.x1 + li.x2) * nx + (li.y1 + li.y2) * ny)

        for idx_b in range(idx_a + 1, len(unlabeled)):
            j = unlabeled[idx_b]
            lj = lines[j]
            da = abs(ang - lj.angle_rad)
            da = min(da, math.pi - da)
            if da > math.radians(3.0):
                continue
            tj1 = lj.x1 * ux + lj.y1 * uy
            tj2 = lj.x2 * ux + lj.y2 * uy
            if tj1 > tj2:
                tj1, tj2 = tj2, tj1
            overlap = min(ti2, tj2) - max(ti1, tj1)
            if overlap < 16.0:
                continue
            rho_j = 0.5 * ((lj.x1 + lj.x2) * nx + (lj.y1 + lj.y2) * ny)
            sep = abs(rho_j - rho_i)
            if not (6.0 <= sep <= 36.0):
                continue
            if overlap < 1.15 * sep:
                continue

            # Decide concrete_beam vs wall
            is_beam = False
            mid_rho = 0.5 * (rho_i + rho_j)
            mid_t = 0.5 * (max(ti1, tj1) + min(ti2, tj2))
            mx = mid_t * ux + mid_rho * nx
            my = mid_t * uy + mid_rho * ny

            near_beam_txt = any(
                min(_point_to_seg_dist(bx, by, li), _point_to_seg_dist(bx, by, lj)) <= 45.0
                for bx, by in beam_pts
            )
            along_grid = (
                (_is_horizontal(li) and any(abs(my - gy) <= 10.0 for gy in grid_ys))
                or (_is_vertical(li) and any(abs(mx - gx) <= 10.0 for gx in grid_xs))
            )
            if ctx.discipline == "structure" or ctx.drawing_type == "beam_plan":
                if near_beam_txt or along_grid or len(col_boxes) >= 2:
                    is_beam = True
            elif near_beam_txt and along_grid:
                is_beam = True

            cls = "concrete_beam" if is_beam else "wall"
            li.semantic = cls
            lj.semantic = cls
            pair_tagged.add(i)
            pair_tagged.add(j)

    # Tag short perpendicular end-caps closing wall/beam ends (e.g. door jamb caps, wall corners)
    for i, ln in enumerate(lines):
        if i in locked or ln.semantic is not None:
            continue
        if not (6.0 <= ln.length <= 36.0):
            continue
        # Check if BOTH endpoints of this short cap touch endpoints of two wall/beam lines
        touched_cls: List[str] = []
        for px, py in ((ln.x1, ln.y1), (ln.x2, ln.y2)):
            for wi in pair_tagged:
                wl = lines[wi]
                if wl.semantic not in ("wall", "concrete_beam"):
                    continue
                if min(math.hypot(px - wl.x1, py - wl.y1), math.hypot(px - wl.x2, py - wl.y2)) <= 5.5:
                    touched_cls.append(wl.semantic)
                    break
        if len(touched_cls) == 2 and touched_cls[0] == touched_cls[1]:
            ln.semantic = touched_cls[0]


def classify_semantics(
    drawing: VectorDrawing,
    ctx: Optional[InstructionContext] = None,
) -> VectorDrawing:
    """Assign official Race 532537 `data-semantic-name` labels in place and return drawing."""
    if ctx is None:
        ctx = InstructionContext()

    w, h = drawing.width, drawing.height
    lines = drawing.lines
    arcs = drawing.arcs
    circles = drawing.circles
    texts = drawing.texts

    # 1. Lock drawing border frame & title block as unlabeled (per official spec)
    locked = _tag_frame_and_title_block(lines, w, h)

    # 2. Axis bubbles (`annotation`) & axis grid lines (`grid`)
    grid_xs, grid_ys = _tag_axis_bubbles_and_grid(lines, circles, texts, locked, w, h)

    # 3. Doors (single / double / unequal-leaf)
    _tag_doors(lines, arcs, locked)

    # 4. Concrete columns, foundations, and piles
    col_boxes = _tag_columns_foundations_piles(lines, circles, texts, locked, grid_xs, grid_ys, ctx)

    # 5. Elevator shafts
    _tag_elevator_shafts(lines, locked)

    # 6. Stair flights
    _tag_stairs(lines, locked)

    # 7. Parking spaces
    _tag_parking_spaces(lines, texts, locked, ctx)

    # 8. Dimension annotations (`annotation`)
    _tag_dimension_annotations(lines, texts, locked, w, h)

    # 9. Windows / curtain walls (`glass`) — architectural plans only (never structural beam/grid triples!)
    if ctx.discipline != "structure":
        _tag_glass_windows(lines, locked)

    # 10. Structural beams (`concrete_beam`), rebar (`rebar`), and walls (`wall`)
    _tag_beams_rebar_and_walls(lines, texts, locked, col_boxes, grid_xs, grid_ys, ctx)

    return drawing
