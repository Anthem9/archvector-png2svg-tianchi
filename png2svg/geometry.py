"""Sub-pixel raster-to-vector geometry engine (skeleton tracing, circle/arc & line fitting).

Outputs ONLY Race 532537 compliant primitives:
- LinePrim (<line>)
- ArcPrim (<path d="M x1 y1 A r r 0 laf sf x2 y2"/>)
- CirclePrim (<circle>)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import approximate_polygon, find_contours, label, regionprops
from skimage.morphology import skeletonize

from .spec import ArcPrim, CirclePrim, LinePrim


# --- Algebraic Circle Fitting (Kasa / Taubin least squares) ---


def fit_circle_algebraic(pts: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
    """Fit circle (cx, cy, r, rms_err, max_err) to 2D points (N, 2) in (x, y) coords."""
    if len(pts) < 5:
        return None
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    u = x - xm
    v = y - ym

    Suu = float(np.dot(u, u))
    Suv = float(np.dot(u, v))
    Svv = float(np.dot(v, v))
    Suuu = float(np.dot(u * u, u))
    Svvv = float(np.dot(v * v, v))
    Suvv = float(np.dot(u, v * v))
    Svuu = float(np.dot(v, u * u))

    det = Suu * Svv - Suv * Suv
    if abs(det) < 1e-9:
        return None

    b1 = 0.5 * (Suuu + Suvv)
    b2 = 0.5 * (Svvv + Svuu)
    uc = (b1 * Svv - b2 * Suv) / det
    vc = (Suu * b2 - Suv * b1) / det

    cx = xm + uc
    cy = ym + vc
    dists = np.hypot(x - cx, y - cy)
    r = float(np.mean(dists))
    if not np.isfinite(r) or r < 3.0:
        return None
    errs = np.abs(dists - r)
    rms = float(np.sqrt(np.mean(errs * errs)))
    mx = float(np.max(errs))
    return (cx, cy, r, rms, mx)


def fit_line_tls(pts: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Total-least-squares (PCA) line fit returning (x1, y1, x2, y2, max_perp_err)."""
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    if len(pts) < 2:
        return (float(x[0]), float(y[0]), float(x[0]), float(y[0]), 0.0)
    mean = np.array([np.mean(x), np.mean(y)], dtype=np.float64)
    centered = pts.astype(np.float64) - mean
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    direction = eigvecs[:, 1]  # Principal axis
    normal = eigvecs[:, 0]
    proj = centered @ direction
    perp = np.abs(centered @ normal)
    t_min = float(np.min(proj))
    t_max = float(np.max(proj))
    p1 = mean + t_min * direction
    p2 = mean + t_max * direction
    return (float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(np.max(perp)))


def _make_arc_from_chain(
    pts: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    stroke_width: float = 1.5,
) -> Optional[Tuple[Optional[ArcPrim], Optional[CirclePrim]]]:
    """Convert an ordered chain of points lying on (cx, cy, r) to ArcPrim or CirclePrim."""
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    unwrapped = np.unwrap(angles)
    delta = float(unwrapped[-1] - unwrapped[0])
    sweep_deg = abs(math.degrees(delta))
    if sweep_deg < 22.0:
        return None

    # Verify monotonicity (no zig-zag backtracking along the arc)
    diffs = np.diff(unwrapped)
    sign = 1.0 if delta >= 0 else -1.0
    backward = float(np.sum(np.maximum(0.0, -sign * diffs)))
    if backward > math.radians(15.0):
        return None

    if sweep_deg >= 325.0:
        return (None, CirclePrim(cx=cx, cy=cy, r=r, stroke_width=stroke_width))

    # Project start/end precisely onto the fitted circle
    a_start = float(unwrapped[0])
    a_end = float(unwrapped[-1])
    x1 = cx + r * math.cos(a_start)
    y1 = cy + r * math.sin(a_start)
    x2 = cx + r * math.cos(a_end)
    y2 = cy + r * math.sin(a_end)
    large_arc = 1 if sweep_deg > 180.0 else 0
    sweep = 1 if delta > 0 else 0
    return (
        ArcPrim(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            r=r,
            large_arc=large_arc,
            sweep=sweep,
            stroke_width=stroke_width,
        ),
        None,
    )


# --- Solid Filled Region Contour Extraction ---


def extract_solid_primitives(solid_mask: np.ndarray) -> Tuple[List[LinePrim], List[CirclePrim]]:
    """Extract outer boundary lines or circles from filled solid CAD shapes (columns, rebar dots)."""
    lines: List[LinePrim] = []
    circles: List[CirclePrim] = []
    if not np.any(solid_mask):
        return (lines, circles)

    lbl = label(solid_mask, connectivity=2)
    for prop in regionprops(lbl):
        if prop.area < 20:
            continue
        ymin, xmin, ymax, xmax = prop.bbox
        bh = ymax - ymin
        bw = xmax - xmin
        bbox_area = float(max(1, bh * bw))
        extent = float(prop.area) / bbox_area
        perim = max(float(prop.perimeter), 1.0)
        circularity = 4.0 * math.pi * float(prop.area) / (perim * perim)

        # Compact filled circular dot (circle has extent ~= pi/4 = 0.785, whereas a square has extent ~= 1.0!)
        if (
            0.68 <= extent <= 0.85
            and circularity >= 0.85
            and max(bh, bw) <= 64
            and abs(bh - bw) <= max(3, 0.15 * max(bh, bw))
        ):
            cy, cx = prop.centroid
            r = math.sqrt(float(prop.area) / math.pi)
            if r >= 4.0:
                circles.append(CirclePrim(cx=float(cx), cy=float(cy), r=float(r), stroke_width=2.0))
                continue

        # Clean axis-aligned rectangular solid block (e.g. solid filled concrete column)
        if extent >= 0.88 and bh >= 8 and bw >= 8:
            x0, y0, x1, y1 = float(xmin), float(ymin), float(xmax - 1), float(ymax - 1)
            lines.append(LinePrim(x0, y0, x1, y0, stroke_width=2.0, from_solid=True))
            lines.append(LinePrim(x1, y0, x1, y1, stroke_width=2.0, from_solid=True))
            lines.append(LinePrim(x1, y1, x0, y1, stroke_width=2.0, from_solid=True))
            lines.append(LinePrim(x0, y1, x0, y0, stroke_width=2.0, from_solid=True))
            continue

        # Polygonal solid boundary (e.g. solid filled concrete column rectangle or thick wall)
        sub = np.pad(prop.image.astype(np.float32), 2, mode="constant", constant_values=0.0)
        contours = find_contours(sub, 0.5)
        if not contours:
            continue
        # Take longest outer contour
        contour = max(contours, key=len)
        # Convert (row, col) to canvas (x, y)
        xy = np.column_stack((contour[:, 1] - 2.0 + xmin, contour[:, 0] - 2.0 + ymin))
        poly = approximate_polygon(xy, tolerance=1.6)
        if len(poly) < 3:
            continue
        for i in range(len(poly) - 1):
            x1, y1 = float(poly[i, 0]), float(poly[i, 1])
            x2, y2 = float(poly[i + 1, 0]), float(poly[i + 1, 1])
            if math.hypot(x2 - x1, y2 - y1) >= 3.0:
                lines.append(
                    LinePrim(x1=x1, y1=y1, x2=x2, y2=y2, stroke_width=2.0, from_solid=True)
                )
    return (lines, circles)


# --- Skeleton Graph Tracing ---


_NEIGHBOR_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _trace_skeleton_chains(
    skel: np.ndarray,
) -> List[Tuple[np.ndarray, bool]]:
    """Decompose a 1px binary skeleton into maximal non-branching ordered (x, y) chains.

    Returns list of (pts_xy, is_closed).
    """
    h, w = skel.shape
    if not np.any(skel):
        return []

    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = ndi.convolve(skel.astype(np.uint8), kernel, mode="constant", cval=0)
    junction_mask = skel & (deg >= 3)
    branch_mask = skel & ~junction_mask

    # Cluster adjacent junction pixels into single junction nodes with exact centroids
    j_lbl, n_junc = ndi.label(junction_mask, structure=np.ones((3, 3), dtype=np.int32))
    junc_centroids: Dict[int, Tuple[float, float]] = {}
    if n_junc > 0:
        j_props = regionprops(j_lbl)
        for jp in j_props:
            cy, cx = jp.centroid
            junc_centroids[jp.label] = (float(cx), float(cy))

    # Trace each 8-connected component in branch_mask
    b_lbl, n_branch = ndi.label(branch_mask, structure=np.ones((3, 3), dtype=np.int32))
    chains: List[Tuple[np.ndarray, bool]] = []

    if n_branch == 0:
        return chains

    # Group pixels per branch label quickly
    ys_all, xs_all = np.where(b_lbl > 0)
    labels_all = b_lbl[ys_all, xs_all]
    order = np.argsort(labels_all, kind="mergesort")
    ys_all = ys_all[order]
    xs_all = xs_all[order]
    labels_all = labels_all[order]
    splits = np.flatnonzero(np.diff(labels_all)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(labels_all)]))

    for s_idx, e_idx in zip(starts, ends):
        ys = ys_all[s_idx:e_idx]
        xs = xs_all[s_idx:e_idx]
        k = len(ys)
        if k < 2:
            # Tiny 1-pixel bridge between two junctions -> keep as 2-point segment if it joins 2 junctions
            if k == 1 and n_junc > 0:
                py, px = int(ys[0]), int(xs[0])
                adj_j = set()
                for dy, dx in _NEIGHBOR_OFFSETS:
                    ny, nx = py + dy, px + dx
                    if 0 <= ny < h and 0 <= nx < w and j_lbl[ny, nx] > 0:
                        adj_j.add(int(j_lbl[ny, nx]))
                if len(adj_j) == 2:
                    j1, j2 = sorted(adj_j)
                    p1 = junc_centroids[j1]
                    p2 = junc_centroids[j2]
                    chains.append((np.array([p1, p2], dtype=np.float64), False))
            continue

        pix_set = {(int(y), int(x)) for y, x in zip(ys, xs)}
        # Build local adjacency inside this branch component
        adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        endpoints: List[Tuple[int, int]] = []
        for p in pix_set:
            py, px = p
            nbrs = []
            for dy, dx in _NEIGHBOR_OFFSETS:
                npix = (py + dy, px + dx)
                if npix in pix_set:
                    nbrs.append(npix)
            adj[p] = nbrs
            if len(nbrs) <= 1:
                endpoints.append(p)

        is_closed = len(endpoints) == 0
        start_pix = endpoints[0] if endpoints else next(iter(pix_set))

        # Walk chain in exact order
        ordered: List[Tuple[int, int]] = [start_pix]
        visited = {start_pix}
        cur = start_pix
        while True:
            nxt = None
            for nb in adj[cur]:
                if nb not in visited:
                    nxt = nb
                    break
            if nxt is None:
                break
            ordered.append(nxt)
            visited.add(nxt)
            cur = nxt

        pts = np.array([(float(x), float(y)) for y, x in ordered], dtype=np.float64)

        if not is_closed and n_junc > 0:
            # Attach touching junction centroid at start and end of open chain
            sy, sx = ordered[0]
            j_start = None
            for dy, dx in _NEIGHBOR_OFFSETS:
                ny, nx = sy + dy, sx + dx
                if 0 <= ny < h and 0 <= nx < w and j_lbl[ny, nx] > 0:
                    j_start = junc_centroids[int(j_lbl[ny, nx])]
                    break
            ey, ex = ordered[-1]
            j_end = None
            for dy, dx in _NEIGHBOR_OFFSETS:
                ny, nx = ey + dy, ex + dx
                if 0 <= ny < h and 0 <= nx < w and j_lbl[ny, nx] > 0:
                    j_end = junc_centroids[int(j_lbl[ny, nx])]
                    break

            parts = []
            if j_start is not None:
                parts.append(np.array([j_start], dtype=np.float64))
            parts.append(pts)
            if j_end is not None:
                parts.append(np.array([j_end], dtype=np.float64))
            pts = np.vstack(parts)

        chains.append((pts, is_closed))

    return chains


# --- Corner Splitting & Primitive Fitting on Chains ---


def _split_chain_at_corners(pts: np.ndarray, window: int = 5, angle_thresh_deg: float = 34.0) -> List[np.ndarray]:
    """Split an open chain at sharp curvature corners (e.g. door leaf meeting 90-deg swing arc)."""
    n = len(pts)
    if n < 2 * window + 3:
        return [pts]

    v1 = pts[window : n - window] - pts[: n - 2 * window]
    v2 = pts[2 * window :] - pts[window : n - window]
    n1 = np.hypot(v1[:, 0], v1[:, 1])
    n2 = np.hypot(v2[:, 0], v2[:, 1])
    valid = (n1 > 1e-6) & (n2 > 1e-6)
    cos_ang = np.ones(len(v1), dtype=np.float64)
    cos_ang[valid] = np.clip(
        (v1[valid, 0] * v2[valid, 0] + v1[valid, 1] * v2[valid, 1]) / (n1[valid] * n2[valid]),
        -1.0,
        1.0,
    )
    angles_deg = np.degrees(np.arccos(cos_ang))

    # Find local maxima above threshold
    split_indices: List[int] = []
    i = 0
    m = len(angles_deg)
    while i < m:
        if angles_deg[i] >= angle_thresh_deg:
            j = i
            while j < m and angles_deg[j] >= angle_thresh_deg:
                j += 1
            peak = i + int(np.argmax(angles_deg[i:j]))
            split_indices.append(peak + window)
            i = j
        else:
            i += 1

    if not split_indices:
        return [pts]

    segs: List[np.ndarray] = []
    prev = 0
    for idx in split_indices:
        if idx - prev >= 2:
            segs.append(pts[prev : idx + 1])
            prev = idx
    if n - 1 - prev >= 1:
        segs.append(pts[prev:])
    return segs if segs else [pts]


def _fit_subchain(
    pts: np.ndarray,
    is_closed: bool,
    max_r: float,
    stroke_width: float,
) -> Tuple[List[LinePrim], List[ArcPrim], List[CirclePrim]]:
    """Fit LinePrim(s), ArcPrim, or CirclePrim to a single skeleton chain."""
    lines: List[LinePrim] = []
    arcs: List[ArcPrim] = []
    circles: List[CirclePrim] = []

    n = len(pts)
    if n < 2:
        return (lines, arcs, circles)

    # 1. Closed loop: test circle first, else polygon -> individual <line>s
    if is_closed:
        if n >= 12:
            cf = fit_circle_algebraic(pts)
            if cf is not None:
                cx, cy, r, rms, mx = cf
                if 4.5 <= r <= max_r and rms <= 1.25 and mx <= 2.4:
                    # Verify angular coverage spans full loop
                    angs = np.sort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
                    gaps = np.diff(np.concatenate((angs, [angs[0] + 2.0 * math.pi])))
                    if float(np.max(gaps)) < math.radians(45.0):
                        circles.append(CirclePrim(cx=cx, cy=cy, r=r, stroke_width=stroke_width))
                        return (lines, arcs, circles)

        closed_pts = np.vstack((pts, pts[0:1]))
        poly = approximate_polygon(closed_pts, tolerance=1.5)
        for i in range(len(poly) - 1):
            x1, y1 = float(poly[i, 0]), float(poly[i, 1])
            x2, y2 = float(poly[i + 1, 0]), float(poly[i + 1, 1])
            if math.hypot(x2 - x1, y2 - y1) >= 2.5:
                lines.append(LinePrim(x1=x1, y1=y1, x2=x2, y2=y2, stroke_width=stroke_width))
        return (lines, arcs, circles)

    # 2. Open chain: check straight line via TLS
    x1, y1, x2, y2, max_err = fit_line_tls(pts)
    seg_len = math.hypot(x2 - x1, y2 - y1)
    if max_err <= 1.55 or n < 8:
        if seg_len >= 2.5:
            lines.append(LinePrim(x1=x1, y1=y1, x2=x2, y2=y2, stroke_width=stroke_width))
        return (lines, arcs, circles)

    # 3. Check pure circular arc (sagitta > 2.0px so flat lines are never mis-fitted as huge arcs)
    if n >= 10:
        cf = fit_circle_algebraic(pts)
        if cf is not None:
            cx, cy, r, rms, mx = cf
            if 5.0 <= r <= max_r and rms <= 1.05 and mx <= 2.2:
                # Compute sagitta relative to chord
                chord_v = pts[-1] - pts[0]
                chord_len = float(np.hypot(chord_v[0], chord_v[1]))
                if chord_len >= 6.0 or (chord_len < 6.0 and n >= 20):
                    # Ensure genuinely curved (max_err vs straight line >= 2.0px)
                    if max_err >= 2.0:
                        res = _make_arc_from_chain(pts, cx, cy, r, stroke_width=stroke_width)
                        if res is not None:
                            arc_p, circ_p = res
                            if circ_p is not None:
                                circles.append(circ_p)
                            elif arc_p is not None:
                                arcs.append(arc_p)
                            return (lines, arcs, circles)

    # 4. Split at sharp curvature corners and fit each sub-piece
    sub_chains = _split_chain_at_corners(pts, window=5, angle_thresh_deg=34.0)
    if len(sub_chains) > 1:
        for sc in sub_chains:
            sl, sa, scirc = _fit_subchain(sc, False, max_r, stroke_width)
            lines.extend(sl)
            arcs.extend(sa)
            circles.extend(scirc)
        return (lines, arcs, circles)

    # 5. Fallback: Douglas-Peucker simplification into individual <line> primitives
    poly = approximate_polygon(pts, tolerance=1.45)
    for i in range(len(poly) - 1):
        px1, py1 = float(poly[i, 0]), float(poly[i, 1])
        px2, py2 = float(poly[i + 1, 0]), float(poly[i + 1, 1])
        if math.hypot(px2 - px1, py2 - py1) >= 2.5:
            lines.append(LinePrim(x1=px1, y1=py1, x2=px2, y2=py2, stroke_width=stroke_width))
    return (lines, arcs, circles)


# --- Post-Processing: Arc Merging, Orthogonal Snapping, Collinear Merging, Deduplication ---


def _merge_complementary_arcs(
    arcs: List[ArcPrim],
    circles: List[CirclePrim],
) -> Tuple[List[ArcPrim], List[CirclePrim]]:
    """Merge complementary arcs belonging to the same circle (e.g. junction-split axis bubbles)."""
    if not arcs:
        return (arcs, circles)

    n = len(arcs)
    params = [a.center_params() for a in arcs]  # (cx, cy, r, start, delta)
    used = [False] * n
    new_arcs: List[ArcPrim] = []
    new_circles = list(circles)

    for i in range(n):
        if used[i]:
            continue
        cxi, cyi, ri, _, _ = params[i]
        group = [i]
        used[i] = True
        for j in range(i + 1, n):
            if used[j]:
                continue
            cxj, cyj, rj, _, _ = params[j]
            if math.hypot(cxi - cxj, cyi - cyj) <= 3.2 and abs(ri - rj) <= max(2.5, 0.12 * max(ri, rj)):
                group.append(j)
                used[j] = True

        if len(group) == 1:
            new_arcs.append(arcs[i])
            continue

        # Compute total angular coverage on a 360-bin ring
        bins = np.zeros(360, dtype=bool)
        cx_avg = float(np.mean([params[k][0] for k in group]))
        cy_avg = float(np.mean([params[k][1] for k in group]))
        r_avg = float(np.mean([params[k][2] for k in group]))
        sw_avg = float(np.mean([arcs[k].stroke_width for k in group]))

        for k in group:
            _, _, _, sa, da = params[k]
            steps = max(4, int(math.ceil(abs(math.degrees(da)))))
            angs = np.linspace(sa, sa + da, steps)
            idxs = np.floor(np.degrees(angs) % 360.0).astype(int) % 360
            bins[idxs] = True

        coverage_deg = int(bins.sum())
        if coverage_deg >= 305:
            new_circles.append(CirclePrim(cx=cx_avg, cy=cy_avg, r=r_avg, stroke_width=sw_avg))
        else:
            # Keep original arcs if not forming a full circle
            for k in group:
                new_arcs.append(arcs[k])

    # Deduplicate near-identical circles
    dedup_circles: List[CirclePrim] = []
    for c in new_circles:
        dup = False
        for ec in dedup_circles:
            if math.hypot(c.cx - ec.cx, c.cy - ec.cy) <= 3.0 and abs(c.r - ec.r) <= 2.5:
                dup = True
                break
        if not dup:
            dedup_circles.append(c)

    return (new_arcs, dedup_circles)


def _snap_orthogonal_lines(lines: List[LinePrim], angle_tol_deg: float = 1.4, max_shift_px: float = 1.8) -> List[LinePrim]:
    """Snap near-horizontal and near-vertical CAD lines to crisp 0/90 deg alignment."""
    out: List[LinePrim] = []
    for ln in lines:
        dx = ln.x2 - ln.x1
        dy = ln.y2 - ln.y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ang = math.degrees(math.atan2(abs(dy), abs(dx)))
        x1, y1, x2, y2 = ln.x1, ln.y1, ln.x2, ln.y2
        if ang <= angle_tol_deg and 0.5 * abs(dy) <= max_shift_px:
            ym = 0.5 * (y1 + y2)
            y1 = y2 = ym
        elif (90.0 - ang) <= angle_tol_deg and 0.5 * abs(dx) <= max_shift_px:
            xm = 0.5 * (x1 + x2)
            x1 = x2 = xm
        out.append(
            LinePrim(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                semantic=ln.semantic,
                stroke_width=ln.stroke_width,
                is_dashed_part=ln.is_dashed_part,
                from_solid=ln.from_solid,
            )
        )
    return out


def _merge_collinear_lines(
    lines: List[LinePrim],
    angle_tol_deg: float = 2.2,
    perp_tol_px: float = 2.2,
    max_gap_px: float = 5.5,
) -> List[LinePrim]:
    """Merge collinear segments that overlap or are separated by tiny junction-thinning gaps."""
    if len(lines) <= 1:
        return lines

    # Canonicalize segment direction so t increases along unit vector u
    items = []
    for idx, ln in enumerate(lines):
        dx = ln.x2 - ln.x1
        dy = ln.y2 - ln.y1
        length = math.hypot(dx, dy)
        if length < 1.0:
            continue
        ang = math.atan2(dy, dx) % math.pi
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        t1 = ln.x1 * ux + ln.y1 * uy
        t2 = ln.x2 * ux + ln.y2 * uy
        if t1 > t2:
            t1, t2 = t2, t1
        rho = 0.5 * ((ln.x1 + ln.x2) * nx + (ln.y1 + ln.y2) * ny)
        items.append([ang, ux, uy, nx, ny, rho, t1, t2, ln.stroke_width, ln.from_solid])

    # Sort by angle bucket, then rho, then t1
    items.sort(key=lambda it: (round(math.degrees(it[0]) / 2.0), round(it[5] / 2.0), it[6]))

    n = len(items)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    ang_tol = math.radians(angle_tol_deg)

    # Compare nearby candidates in angle-sorted order
    for i in range(n):
        ai, uxi, uyi, nxi, nyi, rhoi, t1i, t2i, _, solid_i = items[i]
        for j in range(i + 1, n):
            aj, uxj, uyj, nxj, nyj, rhoj, t1j, t2j, _, solid_j = items[j]
            if solid_i != solid_j:
                continue
            da = abs(ai - aj)
            da = min(da, math.pi - da)
            if da > ang_tol:
                if abs(ai - aj) > ang_tol and (math.pi - abs(ai - aj)) > ang_tol:
                    continue
            # Check perpendicular distance of segment j endpoints to line i
            # Reconstruct endpoints of j
            x1j = uxj * t1j + nxj * rhoj
            y1j = uyj * t1j + nyj * rhoj
            x2j = uxj * t2j + nxj * rhoj
            y2j = uyj * t2j + nyj * rhoj
            d1 = abs((x1j * nxi + y1j * nyi) - rhoi)
            d2 = abs((x2j * nxi + y2j * nyi) - rhoi)
            if max(d1, d2) > perp_tol_px:
                continue
            # Project j onto line i
            p1 = x1j * uxi + y1j * uyi
            p2 = x2j * uxi + y2j * uyi
            if p1 > p2:
                p1, p2 = p2, p1
            gap = max(t1i, p1) - min(t2i, p2)
            if gap <= max_gap_px:
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged: List[LinePrim] = []
    for idxs in groups.values():
        if len(idxs) == 1:
            _, ux, uy, nx, ny, rho, t1, t2, sw, solid = items[idxs[0]]
            merged.append(
                LinePrim(
                    x1=ux * t1 + nx * rho,
                    y1=uy * t1 + ny * rho,
                    x2=ux * t2 + nx * rho,
                    y2=uy * t2 + ny * rho,
                    stroke_width=sw,
                    from_solid=solid,
                )
            )
            continue

        # Length-weighted average direction and rho
        weights = np.array([max(1.0, items[k][7] - items[k][6]) for k in idxs], dtype=np.float64)
        # Double-angle averaging for undirected orientations
        angs = np.array([items[k][0] for k in idxs], dtype=np.float64)
        mean_ang = 0.5 * math.atan2(
            float(np.sum(weights * np.sin(2.0 * angs))),
            float(np.sum(weights * np.cos(2.0 * angs))),
        )
        mean_ang %= math.pi
        ux, uy = math.cos(mean_ang), math.sin(mean_ang)
        nx, ny = -uy, ux

        # Re-project all endpoints onto merged axis and cluster intervals separated by > max_gap_px
        intervals: List[Tuple[float, float]] = []
        rhos = []
        sws = []
        solid_flag = items[idxs[0]][9]
        for k in idxs:
            _, uxk, uyk, nxk, nyk, rhok, t1k, t2k, swk, _ = items[k]
            x1 = uxk * t1k + nxk * rhok
            y1 = uyk * t1k + nyk * rhok
            x2 = uxk * t2k + nxk * rhok
            y2 = uyk * t2k + nyk * rhok
            p1 = x1 * ux + y1 * uy
            p2 = x2 * ux + y2 * uy
            if p1 > p2:
                p1, p2 = p2, p1
            intervals.append((p1, p2))
            rhos.append(0.5 * ((x1 + x2) * nx + (y1 + y2) * ny))
            sws.append(swk)

        rho_avg = float(np.average(rhos, weights=weights))
        sw_avg = float(np.average(sws, weights=weights))
        intervals.sort()
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s - cur_e <= max_gap_px:
                cur_e = max(cur_e, e)
            else:
                merged.append(
                    LinePrim(
                        x1=ux * cur_s + nx * rho_avg,
                        y1=uy * cur_s + ny * rho_avg,
                        x2=ux * cur_e + nx * rho_avg,
                        y2=uy * cur_e + ny * rho_avg,
                        stroke_width=sw_avg,
                        from_solid=solid_flag,
                    )
                )
                cur_s, cur_e = s, e
        merged.append(
            LinePrim(
                x1=ux * cur_s + nx * rho_avg,
                y1=uy * cur_s + ny * rho_avg,
                x2=ux * cur_e + nx * rho_avg,
                y2=uy * cur_e + ny * rho_avg,
                stroke_width=sw_avg,
                from_solid=solid_flag,
            )
        )

    return merged


def _prune_and_dedup_lines(lines: List[LinePrim], min_len: float = 3.5) -> List[LinePrim]:
    """Remove micro-spurs and near-duplicate overlapping lines."""
    # Sort longest first so longer clean lines suppress short duplicate artifacts
    kept: List[LinePrim] = []
    for ln in sorted(lines, key=lambda l: -l.length):
        if ln.length < min_len:
            continue
        is_dup = False
        ang = ln.angle_rad
        for ex in kept:
            da = abs(ang - ex.angle_rad)
            da = min(da, math.pi - da)
            if da > math.radians(3.0):
                continue
            # Check distance of both endpoints of ln to segment ex
            ex_dx = ex.x2 - ex.x1
            ex_dy = ex.y2 - ex.y1
            ex_l2 = ex_dx * ex_dx + ex_dy * ex_dy
            if ex_l2 < 1e-6:
                continue
            ok = True
            for px, py in ((ln.x1, ln.y1), (ln.x2, ln.y2)):
                t = ((px - ex.x1) * ex_dx + (py - ex.y1) * ex_dy) / ex_l2
                tc = max(0.0, min(1.0, t))
                qx = ex.x1 + tc * ex_dx
                qy = ex.y1 + tc * ex_dy
                if math.hypot(px - qx, py - qy) > 2.4:
                    ok = False
                    break
            if ok:
                is_dup = True
                break
        if not is_dup:
            kept.append(ln)
    return kept


def _snap_corner_endpoints(lines: List[LinePrim], snap_tol: float = 2.6) -> List[LinePrim]:
    """Snap orthogonal line endpoints near perpendicular intersections so corners close crisply."""
    if not lines:
        return lines

    # Snap H-line endpoints to nearby V-lines and vice versa
    h_idxs = [i for i, l in enumerate(lines) if abs(l.y1 - l.y2) <= 0.5]
    v_idxs = [i for i, l in enumerate(lines) if abs(l.x1 - l.x2) <= 0.5]

    for hi in h_idxs:
        hl = lines[hi]
        hy = 0.5 * (hl.y1 + hl.y2)
        hx_min, hx_max = (hl.x1, hl.x2) if hl.x1 <= hl.x2 else (hl.x2, hl.x1)
        for vi in v_idxs:
            vl = lines[vi]
            vx = 0.5 * (vl.x1 + vl.x2)
            vy_min, vy_max = (vl.y1, vl.y2) if vl.y1 <= vl.y2 else (vl.y2, vl.y1)
            if vy_min - snap_tol <= hy <= vy_max + snap_tol:
                if abs(hl.x1 - vx) <= snap_tol:
                    hl.x1 = vx
                if abs(hl.x2 - vx) <= snap_tol:
                    hl.x2 = vx
            if hx_min - snap_tol <= vx <= hx_max + snap_tol:
                if abs(vl.y1 - hy) <= snap_tol:
                    vl.y1 = hy
                if abs(vl.y2 - hy) <= snap_tol:
                    vl.y2 = hy

    return lines


def vectorize_geometry(
    thin_mask: np.ndarray,
    solid_mask: np.ndarray,
    edt: np.ndarray,
    estimated_stroke_px: float = 1.5,
) -> Tuple[List[LinePrim], List[ArcPrim], List[CirclePrim]]:
    """Run full sub-pixel vectorization on clean non-text geometry masks."""
    h, w = thin_mask.shape
    max_r = 0.48 * float(min(h, w))

    # 1. Extract outer contours / circles from solid filled regions
    solid_lines, solid_circles = extract_solid_primitives(solid_mask)

    # 2. Skeletonize thin linework and trace topological chains
    skel = skeletonize(thin_mask)
    chains = _trace_skeleton_chains(skel)

    lines: List[LinePrim] = list(solid_lines)
    arcs: List[ArcPrim] = []
    circles: List[CirclePrim] = list(solid_circles)

    for pts, is_closed in chains:
        # Estimate chain stroke width from EDT
        xs_i = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
        ys_i = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
        vals = edt[ys_i, xs_i]
        sw = float(2.0 * np.median(vals)) if vals.size > 0 else estimated_stroke_px
        sw = max(1.0, min(sw, 5.0))

        sl, sa, sc = _fit_subchain(pts, is_closed, max_r=max_r, stroke_width=sw)
        lines.extend(sl)
        arcs.extend(sa)
        circles.extend(sc)

    # 3. Merge complementary arcs into full circles (e.g. junction-split axis bubbles)
    arcs, circles = _merge_complementary_arcs(arcs, circles)

    # 4. Orthogonal snapping, collinear junction bridging, corner closing & deduplication
    lines = _snap_orthogonal_lines(lines)
    lines = _merge_collinear_lines(lines, angle_tol_deg=2.2, perp_tol_px=2.4, max_gap_px=7.5)
    lines = _snap_orthogonal_lines(lines)
    lines = _snap_corner_endpoints(lines)
    lines = _prune_and_dedup_lines(lines, min_len=3.5)

    # Deterministic ordering
    lines.sort(key=lambda l: (round(min(l.y1, l.y2), 1), round(min(l.x1, l.x2), 1), -round(l.length, 1)))
    arcs.sort(key=lambda a: (round(a.y1, 1), round(a.x1, 1), round(a.r, 1)))
    circles.sort(key=lambda c: (round(c.cy, 1), round(c.cx, 1), round(c.r, 1)))

    return (lines, arcs, circles)
