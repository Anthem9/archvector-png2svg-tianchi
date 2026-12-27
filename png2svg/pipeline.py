"""End-to-end deterministic PNG2SVG reconstruction pipeline + naive baseline for ablation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image
from skimage.measure import approximate_polygon, find_contours

from .geometry import vectorize_geometry
from .instruction_parser import InstructionContext, parse_instruction_md
from .preprocess import preprocess_drawing
from .semantics import classify_semantics
from .spec import LinePrim, VectorDrawing
from .text_extractor import extract_text_regions


def reconstruct_drawing(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    instruction_path: Optional[Union[str, Path]] = None,
    use_tesseract: bool = True,
) -> VectorDrawing:
    """Run full ArchVector-PNG2SVG pipeline on a single engineering drawing PNG."""
    t0 = time.perf_counter()
    ctx = parse_instruction_md(Path(instruction_path)) if instruction_path else InstructionContext()

    # Stage 1: Adaptive preprocessing, polarity normalization, solid/thin separation
    prep = preprocess_drawing(image_input)

    # Stage 2: Offline text/dimension separation and OCR recovery
    texts, text_mask = extract_text_regions(
        gray=prep.gray,
        fg_mask=prep.fg_mask,
        solid_mask=prep.solid_mask,
        edt=prep.edt,
        use_tesseract=use_tesseract,
    )

    # Stage 3: Sub-pixel vectorization on clean non-text geometry
    clean_thin = prep.thin_mask & ~text_mask
    lines, arcs, circles = vectorize_geometry(
        thin_mask=clean_thin,
        solid_mask=prep.solid_mask,
        edt=prep.edt,
        estimated_stroke_px=prep.estimated_stroke_px,
    )

    drawing = VectorDrawing(
        width=prep.width,
        height=prep.height,
        lines=lines,
        arcs=arcs,
        circles=circles,
        texts=texts,
        metadata={
            "pipeline": "ArchVector-PNG2SVG",
            "discipline": ctx.discipline,
            "drawing_type": ctx.drawing_type,
            "inverted_bg": prep.inverted,
            "estimated_stroke_px": round(prep.estimated_stroke_px, 2),
        },
    )

    # Stage 4: Deterministic 30-class engineering semantic classification
    classify_semantics(drawing, ctx=ctx)

    drawing.metadata["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    return drawing


def reconstruct_naive_baseline(
    image_input: Union[str, Path, Image.Image, np.ndarray],
) -> VectorDrawing:
    """Naive unmerged contour-tracing baseline (for quantitative ablation study).

    Applies simple global Otsu binarization + raw marching-squares contours simplified into
    unmerged, unlabeled <line> segments, with zero text separation, zero arc/circle fitting,
    zero collinear/orthogonal refinement, and zero semantic classification.
    """
    t0 = time.perf_counter()
    prep = preprocess_drawing(image_input)
    # Raw contour extraction on full foreground (including text strokes)
    contours = find_contours(prep.fg_mask.astype(np.float32), 0.5)
    lines = []
    for c in contours:
        if len(c) < 3:
            continue
        poly = approximate_polygon(c, tolerance=2.5)
        for i in range(len(poly) - 1):
            y1, x1 = float(poly[i, 0]), float(poly[i, 1])
            y2, x2 = float(poly[i + 1, 0]), float(poly[i + 1, 1])
            if np.hypot(x2 - x1, y2 - y1) >= 2.0:
                lines.append(LinePrim(x1=x1, y1=y1, x2=x2, y2=y2, semantic=None, stroke_width=1.5))

    return VectorDrawing(
        width=prep.width,
        height=prep.height,
        lines=lines,
        arcs=[],
        circles=[],
        texts=[],
        metadata={
            "pipeline": "NaiveContourBaseline",
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        },
    )
