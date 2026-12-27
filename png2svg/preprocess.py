"""Adaptive preprocessing, polarity normalization, denoising, and solid/thin separation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu, threshold_sauvola
from skimage.morphology import binary_dilation, binary_opening, disk


@dataclass
class PreprocessedDrawing:
    """Preprocessed raster representation of an engineering drawing."""

    width: int
    height: int
    rgb: np.ndarray  # (H, W, 3) uint8 normalized to light background
    gray: np.ndarray  # (H, W) uint8 normalized to light background (0=ink, 255=paper)
    fg_mask: np.ndarray  # (H, W) bool clean binary foreground
    thin_mask: np.ndarray  # (H, W) bool thin linework + text mask
    solid_mask: np.ndarray  # (H, W) bool thick filled regions (e.g. solid columns, rebar dots)
    edt: np.ndarray  # (H, W) float32 Euclidean distance transform of fg_mask
    inverted: bool  # True if original image had a dark background
    estimated_stroke_px: float


def load_image_rgb(image_input: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """Load an engineering drawing image as RGB uint8, compositing alpha over white."""
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        if arr.shape[2] == 4:
            alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
            rgb = arr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
            return np.clip(rgb, 0, 255).astype(np.uint8)
        return arr[:, :, :3].astype(np.uint8)

    if isinstance(image_input, Image.Image):
        img = image_input
    else:
        img = Image.open(image_input)

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(bg, rgba).convert("RGB")
        return np.asarray(comp, dtype=np.uint8)

    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _remove_isolated_speckles(mask: np.ndarray, max_speckle_area: int = 3) -> np.ndarray:
    """Remove isolated 1..3px scan noise speckles while preserving punctuation near glyphs."""
    labeled, num = ndi.label(mask, structure=np.ones((3, 3), dtype=np.int32))
    if num == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    small_ids = np.where((counts > 0) & (counts <= max_speckle_area))[0]
    if len(small_ids) == 0:
        return mask

    # Keep small components that sit very close (<= 7px) to a larger component (e.g. decimal point '.')
    large_mask = mask & ~np.isin(labeled, small_ids)
    near_large = binary_dilation(large_mask, disk(7))
    small_mask = np.isin(labeled, small_ids)
    kept_small = small_mask & near_large
    return large_mask | kept_small


def preprocess_drawing(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    solid_half_width_px: float = 4.2,
) -> PreprocessedDrawing:
    """Run polarity-aware adaptive binarization, speckle denoising, and solid-region separation.

    Preserves crisp 1px CAD lines (grid lines, dimension ticks, anti-aliased strokes) while
    remaining robust to Gaussian scan noise and uneven lighting.
    """
    rgb = load_image_rgb(image_input)
    h, w = rgb.shape[:2]

    # Luminance (Rec. 709)
    gray_f = (
        0.2126 * rgb[:, :, 0].astype(np.float32)
        + 0.7152 * rgb[:, :, 1].astype(np.float32)
        + 0.0722 * rgb[:, :, 2].astype(np.float32)
    )

    # Detect background polarity from border strips
    border = np.concatenate(
        [gray_f[0, :], gray_f[-1, :], gray_f[:, 0], gray_f[:, -1]]
    )
    bg_median = float(np.median(border))
    inverted = bg_median < 128.0
    if inverted:
        rgb = (255 - rgb).astype(np.uint8)
        gray_f = 255.0 - gray_f
        bg_median = 255.0 - bg_median

    gray = np.clip(np.rint(gray_f), 0, 255).astype(np.uint8)

    # Measure background noise level from upper quartile of pixels
    hi_vals = gray_f[gray_f >= np.percentile(gray_f, 75)]
    bg_mad = float(np.median(np.abs(hi_vals - np.median(hi_vals)))) if hi_vals.size else 0.0
    noise_sigma = 1.4826 * bg_mad

    # Adaptive thresholding combining Sauvola local contrast with noise-aware global floor
    win = 31 if min(h, w) >= 64 else max(5, (min(h, w) // 2) * 2 - 1)
    if noise_sigma < 2.5:
        # Clean digital CAD raster export: threshold firmly enough that 1px anti-aliased gray halos
        # do not fuse adjacent text characters, while preserving thin CAD strokes and colored layers
        min_ch = np.min(rgb, axis=2).astype(np.float32)
        fg_global = (gray_f < min(208.0, bg_median - 38.0)) | (min_ch < min(195.0, bg_median - 52.0))
        fg_mask = fg_global
    else:
        # Noisy / scanned / JPEG-compressed blueprint: local background estimation + adaptive margin
        bg_local = ndi.median_filter(gray_f, size=15)
        t_sauv = threshold_sauvola(gray, window_size=win, k=0.14)
        contrast_drop = bg_local - gray_f
        fg_mask = (contrast_drop > max(44.0, 4.4 * noise_sigma)) & (gray_f < np.maximum(t_sauv, 175.0))
        fg_mask = _remove_isolated_speckles(fg_mask, max_speckle_area=5)
        # Bridge 1px noise breaks along thin strokes without merging adjacent glyphs
        fg_mask = ndi.binary_closing(fg_mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool))

    # Distance transform for stroke width analysis
    edt = ndi.distance_transform_edt(fg_mask).astype(np.float32)

    # Estimate typical thin line stroke width from skeleton/ridge pixels
    fg_edt = edt[fg_mask]
    if fg_edt.size > 0:
        # Median half-width of non-solid foreground * 2
        thin_vals = fg_edt[fg_edt < solid_half_width_px]
        est_stroke = float(2.0 * np.median(thin_vals)) if thin_vals.size > 0 else 2.0
    else:
        est_stroke = 2.0

    # Separate filled solid regions (e.g. solid filled concrete columns, thick filled walls, rebar dots)
    # Use rectangular/disk opening and recover ONLY crisp interior box (avoid leaking along attached beams!)
    r_open = max(3, int(round(solid_half_width_px)))
    solid_core = binary_opening(fg_mask, disk(r_open))
    solid_mask = np.zeros_like(fg_mask, dtype=bool)
    if np.any(solid_core):
        c_lbl, n_c = ndi.label(solid_core)
        for cid in range(1, n_c + 1):
            ys, xs = np.where(c_lbl == cid)
            if ys.size < 16:
                continue
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            core_fill = float(ys.size) / float(max(1, (y1 - y0) * (x1 - x0)))
            if core_fill >= 0.72:
                # Rectangular solid block (e.g. concrete column): expand cleanly to its exact box bounds
                ey0 = max(0, y0 - r_open)
                ey1 = min(h, y1 + r_open)
                ex0 = max(0, x0 - r_open)
                ex1 = min(w, x1 + r_open)
                # Refine exact edges where >= 60% of the row/col is foreground
                sub_fg = fg_mask[ey0:ey1, ex0:ex1]
                row_cov = sub_fg.mean(axis=1) >= 0.55
                col_cov = sub_fg.mean(axis=0) >= 0.55
                if np.any(row_cov) and np.any(col_cov):
                    ry = np.where(row_cov)[0]
                    rx = np.where(col_cov)[0]
                    solid_mask[ey0 + ry[0] : ey0 + ry[-1] + 1, ex0 + rx[0] : ex0 + rx[-1] + 1] = True
                else:
                    solid_mask[ey0:ey1, ex0:ex1] |= sub_fg
            else:
                comp_mask = c_lbl == cid
                solid_mask |= binary_dilation(comp_mask, disk(r_open)) & fg_mask

    thin_mask = fg_mask & ~solid_mask

    return PreprocessedDrawing(
        width=w,
        height=h,
        rgb=rgb,
        gray=gray,
        fg_mask=fg_mask,
        thin_mask=thin_mask,
        solid_mask=solid_mask,
        edt=edt,
        inverted=inverted,
        estimated_stroke_px=max(1.0, min(est_stroke, 6.0)),
    )
