"""Official-metric-aligned 100-point evaluator for Tianchi Race 532537 (PNG2SVG).

Implements all 4 official scoring dimensions faithfully:
1. Vector Primitive Matching F1 (40%): 4px geometric-overlap F1 over <line>, <path> arc, <circle>,
   accepting reasonable collinear splitting and circle <-> complementary arcs equivalence.
2. Engineering Semantic Category Macro-F1 (30%): arithmetic mean F1 across union(ref, pred)
   target classes (false-positive absent classes contribute 0.0 to the mean!).
3. Rendered Drawing Consistency F1 (20%): strip <text>, render geometry at native WxH,
   compute bidirectional pixel coverage F1 within 4px tolerance.
4. Text Recognition & Localization F1 (10%): character-by-character F1 after equivalence
   normalization (e.g. 6B25 == 6Φ25), requiring center offset <= 0.5*H_ref,
   font size in [0.5, 2.0]*H_ref, and orientation error <= 30 deg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .spec import (
    ALL_VALID_SEMANTIC_CLASSES,
    GEOM_TOL_PX,
    SCORING_WEIGHTS,
    TEXT_ANGLE_TOL_DEG,
    TEXT_CENTER_TOL_RATIO,
    TEXT_SIZE_MAX_RATIO,
    TEXT_SIZE_MIN_RATIO,
    VectorDrawing,
)


@dataclass
class EvaluationResult:
    """Detailed official-metric evaluation report for one drawing."""

    case_id: str
    total_score: float
    vector_f1: float
    vector_precision: float
    vector_recall: float
    semantic_f1: float
    render_f1: float
    render_precision: float
    render_recall: float
    text_f1: float
    text_precision: float
    text_recall: float
    per_class_f1: Dict[str, float] = field(default_factory=dict)
    pred_primitives: int = 0
    ref_primitives: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "case_id": self.case_id,
            "total_score": round(self.total_score, 2),
            "vector_f1": round(self.vector_f1, 4),
            "vector_precision": round(self.vector_precision, 4),
            "vector_recall": round(self.vector_recall, 4),
            "semantic_f1": round(self.semantic_f1, 4),
            "render_f1": round(self.render_f1, 4),
            "render_precision": round(self.render_precision, 4),
            "render_recall": round(self.render_recall, 4),
            "text_f1": round(self.text_f1, 4),
            "text_precision": round(self.text_precision, 4),
            "text_recall": round(self.text_recall, 4),
            "per_class_f1": {k: round(v, 4) for k, v in sorted(self.per_class_f1.items())},
            "pred_primitives": self.pred_primitives,
            "ref_primitives": self.ref_primitives,
        }


def _f1(p: float, r: float) -> float:
    return (2.0 * p * r / (p + r)) if (p + r) > 1e-12 else 0.0


def _sample_lines_with_angles(
    drawing: VectorDrawing,
    semantic_filter: Optional[str] = None,
    step: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample points and tangent angles (in [0, pi)) along <line> primitives."""
    pts_list = []
    angs_list = []
    for ln in drawing.lines:
        if semantic_filter is not None and ln.semantic != semantic_filter:
            continue
        pts = ln.sample_points(step=step)
        pts_list.append(pts)
        angs_list.append(np.full(len(pts), ln.angle_rad, dtype=np.float64))
    if not pts_list:
        return (np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64))
    return (np.vstack(pts_list), np.concatenate(angs_list))


def _sample_curves(
    drawing: VectorDrawing,
    semantic_filter: Optional[str] = None,
    step: float = 1.5,
) -> np.ndarray:
    """Sample points along <path> arcs and <circle> primitives (unified for circle/arc equivalence)."""
    pts_list = []
    for arc in drawing.arcs:
        if semantic_filter is not None and arc.semantic != semantic_filter:
            continue
        pts_list.append(arc.sample_points(step=step))
    for c in drawing.circles:
        if semantic_filter is not None and c.semantic != semantic_filter:
            continue
        pts_list.append(c.sample_points(step=step))
    if not pts_list:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(pts_list)


def _oriented_overlap_counts(
    pts_a: np.ndarray,
    angs_a: np.ndarray,
    pts_b: np.ndarray,
    angs_b: np.ndarray,
    tol_px: float = GEOM_TOL_PX,
    ang_tol_deg: float = 18.0,
) -> int:
    """Count points in A matched to a point in B within tol_px and orientation within ang_tol_deg."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0
    tree_b = cKDTree(pts_b)
    # Query k=6 nearest neighbors to handle X-crossings where closest point might belong to orthogonal line
    k = min(6, len(pts_b))
    dists, idxs = tree_b.query(pts_a, k=k, distance_upper_bound=tol_px)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    ang_tol = math.radians(ang_tol_deg)
    matched = 0
    n_b = len(pts_b)
    for i in range(len(pts_a)):
        ai = angs_a[i]
        ok = False
        for d, j in zip(dists[i], idxs[i]):
            if not np.isfinite(d) or j >= n_b:
                break
            da = abs(ai - angs_b[j])
            da = min(da, math.pi - da)
            if da <= ang_tol:
                ok = True
                break
        if ok:
            matched += 1
    return matched


def _point_overlap_count(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    tol_px: float = GEOM_TOL_PX,
) -> int:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0
    tree_b = cKDTree(pts_b)
    dists, _ = tree_b.query(pts_a, k=1, distance_upper_bound=tol_px)
    return int(np.sum(np.isfinite(dists)))


def compute_vector_f1(
    pred: VectorDrawing,
    ref: VectorDrawing,
    tol_px: float = GEOM_TOL_PX,
    semantic_filter: Optional[str] = None,
) -> Tuple[float, float, float]:
    """Compute geometric-overlap (F1, Precision, Recall) for lines + arcs/circles within tol_px."""
    pl_pts, pl_angs = _sample_lines_with_angles(pred, semantic_filter=semantic_filter)
    rl_pts, rl_angs = _sample_lines_with_angles(ref, semantic_filter=semantic_filter)
    pc_pts = _sample_curves(pred, semantic_filter=semantic_filter)
    rc_pts = _sample_curves(ref, semantic_filter=semantic_filter)

    n_pred = len(pl_pts) + len(pc_pts)
    n_ref = len(rl_pts) + len(rc_pts)
    if n_pred == 0 and n_ref == 0:
        return (1.0, 1.0, 1.0)
    if n_pred == 0 or n_ref == 0:
        return (0.0, 0.0, 0.0)

    tp_p = _oriented_overlap_counts(pl_pts, pl_angs, rl_pts, rl_angs, tol_px=tol_px) + _point_overlap_count(
        pc_pts, rc_pts, tol_px=tol_px
    )
    tp_r = _oriented_overlap_counts(rl_pts, rl_angs, pl_pts, pl_angs, tol_px=tol_px) + _point_overlap_count(
        rc_pts, pc_pts, tol_px=tol_px
    )

    prec = tp_p / float(n_pred)
    rec = tp_r / float(n_ref)
    return (_f1(prec, rec), prec, rec)


def compute_semantic_macro_f1(
    pred: VectorDrawing,
    ref: VectorDrawing,
    tol_px: float = GEOM_TOL_PX,
) -> Tuple[float, Dict[str, float]]:
    """Compute macro-average F1 across union(ref_classes, pred_classes) target categories."""
    pred_classes = {
        p.semantic
        for p in list(pred.lines) + list(pred.arcs) + list(pred.circles)
        if p.semantic in ALL_VALID_SEMANTIC_CLASSES
    }
    ref_classes = {
        p.semantic
        for p in list(ref.lines) + list(ref.arcs) + list(ref.circles)
        if p.semantic in ALL_VALID_SEMANTIC_CLASSES
    }
    union_classes = sorted(pred_classes | ref_classes)
    if not union_classes:
        return (1.0, {})

    per_class: Dict[str, float] = {}
    for cls in union_classes:
        f1_c, _, _ = compute_vector_f1(pred, ref, tol_px=tol_px, semantic_filter=cls)
        per_class[cls] = f1_c
    macro_f1 = float(np.mean(list(per_class.values())))
    return (macro_f1, per_class)


def render_geometry_mask(drawing: VectorDrawing, stroke_width: int = 2) -> np.ndarray:
    """Render geometry primitives (excluding <text>) at native WxH into a crisp binary mask."""
    w, h = int(drawing.width), int(drawing.height)
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)

    for ln in drawing.lines:
        draw.line([(ln.x1, ln.y1), (ln.x2, ln.y2)], fill=255, width=stroke_width)

    for arc in drawing.arcs:
        pts = arc.sample_points(step=1.0)
        if len(pts) >= 2:
            xy = [(float(p[0]), float(p[1])) for p in pts]
            draw.line(xy, fill=255, width=stroke_width)

    for c in drawing.circles:
        pts = c.sample_points(step=1.0)
        if len(pts) >= 3:
            xy = [(float(p[0]), float(p[1])) for p in pts] + [(float(pts[0, 0]), float(pts[0, 1]))]
            draw.line(xy, fill=255, width=stroke_width)

    return np.asarray(img, dtype=np.uint8) > 0


def compute_render_f1(
    pred: VectorDrawing,
    ref: VectorDrawing,
    tol_px: float = GEOM_TOL_PX,
) -> Tuple[float, float, float]:
    """Compute bidirectional pixel coverage F1 within tol_px after stripping <text>."""
    if pred.width != ref.width or pred.height != ref.height:
        return (0.0, 0.0, 0.0)

    pred_mask = render_geometry_mask(pred, stroke_width=2)
    ref_mask = render_geometry_mask(ref, stroke_width=2)

    n_pred = int(pred_mask.sum())
    n_ref = int(ref_mask.sum())
    if n_pred == 0 and n_ref == 0:
        return (1.0, 1.0, 1.0)
    if n_pred == 0 or n_ref == 0:
        return (0.0, 0.0, 0.0)

    # Distance to nearest foreground pixel in ref and pred
    dist_to_ref = ndi.distance_transform_edt(~ref_mask)
    dist_to_pred = ndi.distance_transform_edt(~pred_mask)

    prec = float(np.mean(dist_to_ref[pred_mask] <= tol_px))
    rec = float(np.mean(dist_to_pred[ref_mask] <= tol_px))
    return (_f1(prec, rec), prec, rec)


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def compute_text_f1(
    pred: VectorDrawing,
    ref: VectorDrawing,
) -> Tuple[float, float, float]:
    """Compute official character-level text recognition & localization F1.

    Match requires:
    - Normalized character identical (e.g. 6B25 == 6Φ25)
    - Center offset <= 0.5 * ref_font_size
    - 0.5 * ref_font_size <= pred_font_size <= 2.0 * ref_font_size
    - Orientation error <= 30 deg
    """
    ref_chars = []
    for t in ref.texts:
        ref_chars.extend(t.character_boxes())
    pred_chars = []
    for t in pred.texts:
        pred_chars.extend(t.character_boxes())

    n_ref = len(ref_chars)
    n_pred = len(pred_chars)
    if n_ref == 0 and n_pred == 0:
        return (1.0, 1.0, 1.0)
    if n_ref == 0 or n_pred == 0:
        return (0.0, 0.0, 0.0)

    # Group by normalized character for fast exact bipartite matching
    ref_by_ch: Dict[str, List[int]] = {}
    for i, item in enumerate(ref_chars):
        ref_by_ch.setdefault(item[0], []).append(i)
    pred_by_ch: Dict[str, List[int]] = {}
    for j, item in enumerate(pred_chars):
        pred_by_ch.setdefault(item[0], []).append(j)

    matched = 0
    big = 1e6
    for ch, r_idxs in ref_by_ch.items():
        p_idxs = pred_by_ch.get(ch)
        if not p_idxs:
            continue
        cost = np.full((len(r_idxs), len(p_idxs)), big, dtype=np.float64)
        for ri, r_idx in enumerate(r_idxs):
            _, rcx, rcy, rfs, rang = ref_chars[r_idx]
            max_dist = TEXT_CENTER_TOL_RATIO * rfs
            min_fs = TEXT_SIZE_MIN_RATIO * rfs
            max_fs = TEXT_SIZE_MAX_RATIO * rfs
            for pj, p_idx in enumerate(p_idxs):
                _, pcx, pcy, pfs, pang = pred_chars[p_idx]
                if not (min_fs <= pfs <= max_fs):
                    continue
                if _angle_diff_deg(rang, pang) > TEXT_ANGLE_TOL_DEG:
                    continue
                dist = math.hypot(pcx - rcx, pcy - rcy)
                if dist <= max_dist:
                    cost[ri, pj] = dist

        row_ind, col_ind = linear_sum_assignment(cost)
        for r_i, c_j in zip(row_ind, col_ind):
            if cost[r_i, c_j] < big * 0.5:
                matched += 1

    prec = matched / float(n_pred)
    rec = matched / float(n_ref)
    return (_f1(prec, rec), prec, rec)


def evaluate_drawing(
    pred: VectorDrawing,
    ref: VectorDrawing,
    case_id: str = "case",
) -> EvaluationResult:
    """Evaluate a predicted VectorDrawing against reference.svg on the exact 100-point rubric."""
    vec_f1, vec_p, vec_r = compute_vector_f1(pred, ref, tol_px=GEOM_TOL_PX)
    sem_f1, per_cls = compute_semantic_macro_f1(pred, ref, tol_px=GEOM_TOL_PX)
    ren_f1, ren_p, ren_r = compute_render_f1(pred, ref, tol_px=GEOM_TOL_PX)
    txt_f1, txt_p, txt_r = compute_text_f1(pred, ref)

    total = 100.0 * (
        SCORING_WEIGHTS["vector_f1"] * vec_f1
        + SCORING_WEIGHTS["semantic_f1"] * sem_f1
        + SCORING_WEIGHTS["render_f1"] * ren_f1
        + SCORING_WEIGHTS["text_f1"] * txt_f1
    )

    return EvaluationResult(
        case_id=case_id,
        total_score=total,
        vector_f1=vec_f1,
        vector_precision=vec_p,
        vector_recall=vec_r,
        semantic_f1=sem_f1,
        render_f1=ren_f1,
        render_precision=ren_p,
        render_recall=ren_r,
        text_f1=txt_f1,
        text_precision=txt_p,
        text_recall=txt_r,
        per_class_f1=per_cls,
        pred_primitives=pred.primitive_count,
        ref_primitives=ref.primitive_count,
    )
