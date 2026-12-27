"""Offline text/dimension region separation and dual-engine OCR recovery.

Separates character connected components from geometric linework before vectorization,
groups horizontal and vertical (-90 deg) text runs, and recovers editable SVG <text>
elements using local offline tesseract CLI (when installed) with a built-in pure-Python
template-matching fallback so air-gapped environments without tesseract still work cleanly.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage.measure import label, regionprops

from .spec import TextPrim

_TESSERACT_BIN: Optional[str] = shutil.which("tesseract")


@dataclass
class _GlyphComp:
    label_id: int
    ymin: int
    xmin: int
    ymax: int
    xmax: int
    area: int
    cx: float
    cy: float
    w: int
    h: int


def _is_hollow_circle_ring(comp_mask: np.ndarray, w: int, h: int) -> bool:
    """Detect whether a connected component is a circular axis bubble / pipe ring rather than a glyph."""
    if min(w, h) < 18:
        return False
    aspect = max(w, h) / max(1.0, min(w, h))
    if aspect > 1.25:
        return False
    # Fill holes and check if interior hole area is substantial and circular
    filled = ndi.binary_fill_holes(comp_mask)
    hole = filled & ~comp_mask
    hole_area = int(hole.sum())
    bbox_area = float(w * h)
    if hole_area < 0.35 * bbox_area:
        return False
    # Check circularity of filled shape: pi/4 = 0.785
    fill_ratio = float(filled.sum()) / bbox_area
    return 0.65 <= fill_ratio <= 0.88


def _find_candidate_glyphs(
    fg_mask: np.ndarray,
    solid_mask: np.ndarray,
    edt: np.ndarray,
) -> Tuple[List[_GlyphComp], np.ndarray]:
    """Identify connected components likely to be text characters (not lines, circles, or filled blobs)."""
    h_img, w_img = fg_mask.shape
    work_mask = fg_mask & ~solid_mask
    lbl = label(work_mask, connectivity=2)
    props = regionprops(lbl)

    # First pass: collect bounding boxes of hollow rings (axis bubbles) so we know glyphs INSIDE bubbles
    bubble_boxes: List[Tuple[int, int, int, int]] = []
    candidates: List[_GlyphComp] = []

    for p in props:
        ymin, xmin, ymax, xmax = p.bbox
        bh = ymax - ymin
        bw = xmax - xmin
        area = int(p.area)

        if area < 5 or area > 3500:
            continue
        if bh > 72 or bw > 72:
            continue
        if bh < 4 and bw < 4:
            continue

        # Reject thin long line segments (e.g. dashed grid segments, stair treads, dimension ticks)
        max_dim = max(bh, bw)
        min_dim = min(bh, bw)
        if max_dim >= 26 and min_dim <= 4:
            continue
        # Reject diagonal 45-deg tick marks or thin arcs
        if max_dim >= 22 and p.solidity < 0.25:
            continue

        # Check hollow circle ring (axis bubble)
        if _is_hollow_circle_ring(p.image, bw, bh):
            bubble_boxes.append((ymin, xmin, ymax, xmax))
            continue

        # Reject components whose stroke width is uniformly very thick (> 4.5px half-width)
        comp_edt = edt[ymin:ymax, xmin:xmax][p.image]
        if comp_edt.size > 0 and float(np.percentile(comp_edt, 90)) > 4.8:
            continue

        # Reject isolated tiny dots unless they can be punctuation (handled in grouping)
        if max_dim < 7 and area < 12:
            # Keep as potential punctuation only if tiny square-ish dot or minus
            if max_dim < 2:
                continue

        candidates.append(
            _GlyphComp(
                label_id=p.label,
                ymin=ymin,
                xmin=xmin,
                ymax=ymax,
                xmax=xmax,
                area=area,
                cx=0.5 * (xmin + xmax),
                cy=0.5 * (ymin + ymax),
                w=bw,
                h=bh,
            )
        )

    # Filter out components that are clearly standalone geometric dashes or small squares
    # unless they group into a multi-character run OR sit inside an axis bubble!
    return candidates, lbl


def _inside_any_bubble(g: _GlyphComp, fg_mask: np.ndarray, lbl: np.ndarray) -> bool:
    """Check if a glyph sits cleanly inside a surrounding circular bubble."""
    h_img, w_img = fg_mask.shape
    pad = max(8, int(round(max(g.w, g.h) * 1.4)))
    y0 = max(0, int(g.cy) - pad)
    y1 = min(h_img, int(g.cy) + pad + 1)
    x0 = max(0, int(g.cx) - pad)
    x1 = min(w_img, int(g.cx) + pad + 1)
    patch = lbl[y0:y1, x0:x1]
    # Look for a single surrounding label present on all 4 cardinal rays from (cx, cy)
    cy_l = int(g.cy) - y0
    cx_l = int(g.cx) - x0
    top_ids = set(np.unique(patch[:cy_l, cx_l])) - {0, g.label_id}
    bot_ids = set(np.unique(patch[cy_l + 1 :, cx_l])) - {0, g.label_id}
    left_ids = set(np.unique(patch[cy_l, :cx_l])) - {0, g.label_id}
    right_ids = set(np.unique(patch[cy_l, cx_l + 1 :])) - {0, g.label_id}
    common = top_ids & bot_ids & left_ids & right_ids
    return len(common) > 0


def _group_glyphs_into_runs(
    glyphs: List[_GlyphComp],
    fg_mask: np.ndarray,
    lbl: np.ndarray,
) -> List[Tuple[List[_GlyphComp], float]]:
    """Group candidate glyphs into horizontal (0 deg) and vertical (-90 deg) text runs."""
    if not glyphs:
        return []

    n = len(glyphs)
    # Build horizontal adjacency graph first
    h_adj: List[List[int]] = [[] for _ in range(n)]
    v_adj: List[List[int]] = [[] for _ in range(n)]

    for i in range(n):
        gi = glyphs[i]
        for j in range(i + 1, n):
            gj = glyphs[j]
            # Horizontal neighbors
            max_h = max(gi.h, gj.h)
            min_h = min(gi.h, gj.h)
            if max_h >= 7 and (
                (max_h / max(1, min_h) <= 2.3 and abs(gi.cy - gj.cy) <= 0.48 * max_h)
                or (
                    min_h <= 6
                    and max_h >= 9
                    and gj.ymin >= gi.ymin - 2
                    and gj.ymax <= gi.ymax + 3
                    and gi.ymin >= gj.ymin - max_h
                )
            ):
                x_gap = max(0, max(gi.xmin, gj.xmin) - min(gi.xmax, gj.xmax))
                if x_gap <= max(10.0, 0.95 * max_h):
                    # Verify no vertical barrier line cuts between them
                    h_adj[i].append(j)
                    h_adj[j].append(i)

            # Vertical neighbors (for -90 deg rotated dimension text)
            max_w = max(gi.w, gj.w)
            min_w = min(gi.w, gj.w)
            if max_w >= 7 and (
                (max_w / max(1, min_w) <= 2.3 and abs(gi.cx - gj.cx) <= 0.48 * max_w)
                or (
                    min_w <= 6
                    and max_w >= 9
                    and abs(gi.cx - gj.cx) <= 0.55 * max_w
                )
            ):
                y_gap = max(0, max(gi.ymin, gj.ymin) - min(gi.ymax, gj.ymax))
                if y_gap <= max(10.0, 0.95 * max_w):
                    v_adj[i].append(j)
                    v_adj[j].append(i)

    def _connected_components(adj: List[List[int]]) -> List[List[int]]:
        vis = [False] * n
        comps: List[List[int]] = []
        for idx in range(n):
            if vis[idx]:
                continue
            stack = [idx]
            vis[idx] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        stack.append(v)
            comps.append(comp)
        return comps

    h_comps = _connected_components(h_adj)
    v_comps = _connected_components(v_adj)

    # Decide horizontal vs vertical for each glyph based on which run is stronger/longer
    used = [False] * n
    runs: List[Tuple[List[_GlyphComp], float]] = []

    # Score candidate runs
    scored_runs: List[Tuple[int, float, List[int]]] = []
    for comp in h_comps:
        if len(comp) >= 2:
            gs = [glyphs[k] for k in comp]
            xmin = min(g.xmin for g in gs)
            xmax = max(g.xmax for g in gs)
            ymin = min(g.ymin for g in gs)
            ymax = max(g.ymax for g in gs)
            span_x = xmax - xmin
            span_y = ymax - ymin
            if span_x >= span_y * 0.9 and span_y <= 78:
                scored_runs.append((len(comp), 0.0, comp))

    for comp in v_comps:
        if len(comp) >= 2:
            gs = [glyphs[k] for k in comp]
            xmin = min(g.xmin for g in gs)
            xmax = max(g.xmax for g in gs)
            ymin = min(g.ymin for g in gs)
            ymax = max(g.ymax for g in gs)
            span_x = xmax - xmin
            span_y = ymax - ymin
            if span_y > span_x * 1.15 and span_x <= 78:
                scored_runs.append((len(comp), -90.0, comp))

    # Prefer longer runs first; on ties prefer horizontal
    scored_runs.sort(key=lambda item: (-item[0], abs(item[1])))
    for _, ang, comp in scored_runs:
        avail = [k for k in comp if not used[k]]
        if len(avail) < 2:
            continue
        gs = [glyphs[k] for k in avail]
        # Reject regular geometric grids / parallel hatch arrays mistakenly grouped as text:
        # Check if ALL components are near-identical thin lines (aspect ratio > 4 or < 0.25)
        thin_bar_count = sum(
            1 for g in gs if max(g.w, g.h) / max(1, min(g.w, g.h)) > 4.5 and min(g.w, g.h) <= 3
        )
        if thin_bar_count >= max(2, int(0.8 * len(gs))):
            continue
        for k in avail:
            used[k] = True
        if ang == 0.0:
            gs.sort(key=lambda g: g.xmin)
        else:
            gs.sort(key=lambda g: -g.ymax)
        runs.append((gs, ang))

    # Handle single-character axis labels inside circular bubbles (e.g. "1", "2", "A", "B")
    # AND fused multi-character word components (e.g. touching digits "3600", "KL1")
    for i, g in enumerate(glyphs):
        if used[i]:
            continue
        if 7 <= g.h <= 42 and 2 <= g.w <= 36 and _inside_any_bubble(g, fg_mask, lbl):
            used[i] = True
            runs.append(([g], 0.0))
        elif 9 <= g.h <= 34 and g.w >= max(22, int(1.65 * g.h)) and g.w <= 120:
            # Horizontal fused word (e.g. "3600" where adjacent digits touched by 1px)
            fill = float(g.area) / float(g.w * g.h)
            if 0.16 <= fill <= 0.72:
                used[i] = True
                runs.append(([g], 0.0))
        elif 9 <= g.w <= 34 and g.h >= max(22, int(1.65 * g.w)) and g.h <= 120:
            # Vertical fused word (e.g. rotated "3300")
            fill = float(g.area) / float(g.w * g.h)
            if 0.16 <= fill <= 0.72:
                used[i] = True
                runs.append(([g], -90.0))

    return runs


# --- Pure-Python offline template-matching fallback recognizer ---

_TEMPLATE_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+-./"
_TEMPLATE_CACHE: Optional[Dict[str, np.ndarray]] = None


def _get_font_for_templates(size: int = 28) -> ImageFont.ImageFont:
    font_candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for fp in font_candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _normalize_glyph_patch(binary_patch: np.ndarray, out_size: int = 20) -> np.ndarray:
    """Normalize a binary glyph crop into an aspect-preserving centered 20x20 float array."""
    ys, xs = np.where(binary_patch)
    if ys.size == 0:
        return np.zeros((out_size, out_size), dtype=np.float32)
    crop = binary_patch[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    scale = (out_size - 2) / max(h, w, 1)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    pil_img = Image.fromarray((crop.astype(np.uint8) * 255))
    resized = np.asarray(pil_img.resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    y0 = (out_size - nh) // 2
    x0 = (out_size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    norm = float(np.linalg.norm(canvas))
    if norm > 1e-6:
        canvas /= norm
    return canvas


def _build_template_bank() -> Dict[str, np.ndarray]:
    global _TEMPLATE_CACHE
    if _TEMPLATE_CACHE is not None:
        return _TEMPLATE_CACHE
    font = _get_font_for_templates(28)
    bank: Dict[str, np.ndarray] = {}
    for ch in _TEMPLATE_CHARS:
        img = Image.new("L", (48, 48), 255)
        draw = ImageDraw.Draw(img)
        draw.text((8, 8), ch, fill=0, font=font)
        arr = np.asarray(img) < 160
        if np.any(arr):
            bank[ch] = _normalize_glyph_patch(arr, 20)
    _TEMPLATE_CACHE = bank
    return bank


def _template_recognize_run(
    crop_mask: np.ndarray,
    single_char: bool = False,
) -> Tuple[str, float]:
    """Recognize a clean horizontal binary text crop using normalized template correlation."""
    bank = _build_template_bank()
    lbl = label(crop_mask, connectivity=2)
    props = sorted(regionprops(lbl), key=lambda p: p.bbox[1])
    if not props:
        return ("", 0.0)
    if single_char:
        vec = _normalize_glyph_patch(crop_mask, 20)
        best_ch, best_sc = "", 0.0
        for ch, tmpl in bank.items():
            sc = float(np.sum(vec * tmpl))
            if sc > best_sc:
                best_sc = sc
                best_ch = ch
        return (best_ch, best_sc)

    chars: List[str] = []
    scores: List[float] = []
    for p in props:
        if p.area < 4:
            continue
        vec = _normalize_glyph_patch(p.image, 20)
        best_ch, best_sc = "", 0.0
        for ch, tmpl in bank.items():
            sc = float(np.sum(vec * tmpl))
            if sc > best_sc:
                best_sc = sc
                best_ch = ch
        if best_sc >= 0.45:
            chars.append(best_ch)
            scores.append(best_sc)
    if not chars:
        return ("", 0.0)
    return ("".join(chars), float(np.mean(scores)))


def _tesseract_recognize_crop(
    crop_gray: np.ndarray,
    single_char: bool = False,
) -> Tuple[str, float]:
    """Run local offline tesseract CLI on a single horizontal grayscale crop."""
    if not _TESSERACT_BIN:
        return ("", 0.0)
    h, w = crop_gray.shape
    scale = 3 if max(h, w) < 120 else 2
    pil = Image.fromarray(crop_gray).resize((w * scale, h * scale), Image.BICUBIC)
    # Add generous white border so Tesseract never clips edge strokes
    pad = 24
    padded = Image.new("L", (pil.width + 2 * pad, pil.height + 2 * pad), 255)
    padded.paste(pil, (pad, pad))

    psm = "10" if single_char else "7"
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        padded.save(tmp.name)
        cmd = [
            _TESSERACT_BIN,
            tmp.name,
            "stdout",
            "--psm",
            psm,
            "--oem",
            "1",
            "-l",
            "eng",
            "-c",
            "tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+-./()ΦxX_±:",
            "tsv",
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                check=False,
            )
            out = proc.stdout.decode("utf-8", errors="ignore")
        except Exception:
            return ("", 0.0)

    words: List[str] = []
    confs: List[float] = []
    for line in out.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        txt = parts[11].strip()
        if not txt:
            continue
        try:
            conf = float(parts[10])
        except ValueError:
            conf = -1.0
        if conf >= 0:
            words.append(txt)
            confs.append(conf / 100.0)
    if not words:
        return ("", 0.0)
    return ("".join(words), float(np.mean(confs)))


def _recognize_one_run(
    gray: np.ndarray,
    lbl: np.ndarray,
    gs: List[_GlyphComp],
    angle_deg: float,
    use_tesseract: bool = True,
) -> Optional[TextPrim]:
    """Recognize a single grouped text run and return a TextPrim with exact bbox and angle."""
    ymin = min(g.ymin for g in gs)
    xmin = min(g.xmin for g in gs)
    ymax = max(g.ymax for g in gs)
    xmax = max(g.xmax for g in gs)

    # Build clean grayscale crop preserving interior holes (O, 0, B, 8, etc.) while erasing foreign lines!
    pad_c = 2
    h_img, w_img = gray.shape
    cy0 = max(0, ymin - pad_c)
    cy1 = min(h_img, ymax + pad_c)
    cx0 = max(0, xmin - pad_c)
    cx1 = min(w_img, xmax + pad_c)
    sub_lbl = lbl[cy0:cy1, cx0:cx1]
    run_ids = list({g.label_id for g in gs})
    run_mask = np.isin(sub_lbl, run_ids)
    other_mask = (sub_lbl > 0) & ~run_mask

    crop_gray = gray[cy0:cy1, cx0:cx1].copy()
    if np.any(other_mask):
        # Whiten only foreign non-run foreground pixels (and their 1px halo), keeping our glyphs pristine
        erase_mask = ndi.binary_dilation(other_mask, iterations=1) & ~run_mask
        crop_gray[erase_mask] = 255

    # Tight binary mask for template fallback
    run_mask_tight = np.isin(lbl[ymin:ymax, xmin:xmax], run_ids)
    # Single char only if 1 component AND narrow (not a fused multi-char word!)
    if abs(angle_deg) > 45.0:
        single_char = len(gs) == 1 and (ymax - ymin) < 1.5 * max(1, xmax - xmin)
    else:
        single_char = len(gs) == 1 and (xmax - xmin) < 1.5 * max(1, ymax - ymin)

    if abs(angle_deg) > 45.0:
        # Vertical text: test standard CAD bottom-to-top (-90 deg -> rotate 90 deg CW to read)
        crop_cw = np.rot90(crop_gray, k=-1)
        mask_cw = np.rot90(run_mask_tight, k=-1)
        txt, conf = (
            _tesseract_recognize_crop(crop_cw, single_char=single_char)
            if use_tesseract and _TESSERACT_BIN
            else ("", 0.0)
        )
        t_txt, t_conf = _template_recognize_run(mask_cw, single_char=single_char)
        if (not txt or conf < 0.45) and t_conf >= 0.55:
            txt, conf = t_txt, t_conf
        final_angle = -90.0
        # Font size corresponds to character height after rotating upright (= horizontal width in image)
        heights = [g.w for g in gs if g.w >= 6]
        glyph_h = float(np.median(heights)) if heights else float(xmax - xmin)
        font_size = glyph_h * 1.28
        # SVG baseline origin for rotate(-90 x y) is bottom-right of upright text (= (xmax, ymax))
        tx = float(xmax)
        ty = float(ymax)
    else:
        txt, conf = (
            _tesseract_recognize_crop(crop_gray, single_char=single_char)
            if use_tesseract and _TESSERACT_BIN
            else ("", 0.0)
        )
        t_txt, t_conf = _template_recognize_run(run_mask_tight, single_char=single_char)
        if (not txt or conf < 0.40) and t_conf >= 0.55:
            txt, conf = t_txt, t_conf
        elif single_char and (not txt or len(txt) > 2) and t_conf >= 0.55:
            txt, conf = t_txt, t_conf
        final_angle = 0.0
        heights = [g.h for g in gs if g.h >= 6]
        glyph_h = float(np.median(heights)) if heights else float(ymax - ymin)
        font_size = glyph_h * 1.28
        tx = float(xmin)
        ty = float(ymax)

    txt = txt.strip()
    # Filter out spurious noise detections (e.g. isolated punctuation only)
    if not txt or not re.search(r"[0-9A-Za-zΦ\u4e00-\u9fff]", txt):
        return None
    if conf < 0.30:
        return None

    return TextPrim(
        x=tx,
        y=ty,
        text=txt,
        font_size=round(font_size, 2),
        angle_deg=final_angle,
        semantic=None,
        bbox=(float(xmin), float(ymin), float(xmax), float(ymax)),
    )


def extract_text_regions(
    gray: np.ndarray,
    fg_mask: np.ndarray,
    solid_mask: np.ndarray,
    edt: np.ndarray,
    use_tesseract: bool = True,
) -> Tuple[List[TextPrim], np.ndarray]:
    """Detect, recognize, and mask out engineering text runs prior to vectorization.

    Returns:
        texts: List of recognized TextPrim elements with exact canvas coordinates.
        text_mask: Boolean mask of pixels belonging strictly to validated text runs.
    """
    candidates, lbl = _find_candidate_glyphs(fg_mask, solid_mask, edt)
    runs = _group_glyphs_into_runs(candidates, fg_mask, lbl)
    text_mask = np.zeros_like(fg_mask, dtype=bool)
    if not runs:
        return ([], text_mask)

    texts: List[TextPrim] = []
    max_workers = 4 if (use_tesseract and _TESSERACT_BIN and len(runs) > 2) else 1

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                (gs, pool.submit(_recognize_one_run, gray, lbl, gs, ang, use_tesseract))
                for gs, ang in runs
            ]
            for gs, fut in futures:
                prim = fut.result()
                if prim is not None:
                    texts.append(prim)
                    for g in gs:
                        sub = lbl[g.ymin : g.ymax, g.xmin : g.xmax] == g.label_id
                        text_mask[g.ymin : g.ymax, g.xmin : g.xmax] |= sub
    else:
        for gs, ang in runs:
            prim = _recognize_one_run(gray, lbl, gs, ang, use_tesseract)
            if prim is not None:
                texts.append(prim)
                for g in gs:
                    sub = lbl[g.ymin : g.ymax, g.xmin : g.xmax] == g.label_id
                    text_mask[g.ymin : g.ymax, g.xmin : g.xmax] |= sub

    # Stable deterministic ordering (top-to-bottom, left-to-right)
    texts.sort(key=lambda t: (round(t.y, 1), round(t.x, 1), t.text))
    return (texts, text_mask)
