"""ArchVector-PNG2SVG: Deterministic zero-GPU engineering drawing raster-to-vector pipeline.

Designed for Alibaba Tianchi Race 532537 (工程图纸矢量重建 PNG2SVG) with 100% offline,
CPU-only execution suitable for air-gapped final-round intranet evaluation.
"""

__version__ = "1.0.0"

from .spec import (
    OFFICIAL_30_CLASSES,
    ANNOTATION_CLASS,
    ALL_VALID_SEMANTIC_CLASSES,
    SCORING_WEIGHTS,
    GEOM_TOL_PX,
    LinePrim,
    ArcPrim,
    CirclePrim,
    TextPrim,
    VectorDrawing,
    normalize_engineering_text,
)

__all__ = [
    "__version__",
    "OFFICIAL_30_CLASSES",
    "ANNOTATION_CLASS",
    "ALL_VALID_SEMANTIC_CLASSES",
    "SCORING_WEIGHTS",
    "GEOM_TOL_PX",
    "LinePrim",
    "ArcPrim",
    "CirclePrim",
    "TextPrim",
    "VectorDrawing",
    "normalize_engineering_text",
]
