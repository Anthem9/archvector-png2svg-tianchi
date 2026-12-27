"""Official Alibaba Tianchi Race 532537 (PNG2SVG) specification, primitives, and geometry math."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

SVG_NAMESPACE = "http://www.w3.org/2000/svg"

OFFICIAL_30_CLASSES: Tuple[str, ...] = (
    "grid",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "elevator",
    "stairs",
    "sink",
    "urinal",
    "toilet",
    "bathtub",
    "squat_toilet",
    "other_plumbing_fixture",
    "drain",
    "table",
    "chair",
    "bed",
    "sofa",
    "opening",
    "glass",
    "wall",
    "concrete_column",
    "steel_column",
    "concrete_beam",
    "steel_beam",
    "parking_space",
    "foundation",
    "pile",
    "rebar",
    "fire_hydrant",
)

ANNOTATION_CLASS = "annotation"
ALL_VALID_SEMANTIC_CLASSES = frozenset(OFFICIAL_30_CLASSES) | {ANNOTATION_CLASS}

CLASS_ZH_NAMES: Dict[str, str] = {
    "grid": "轴线轴网",
    "single_leaf_door": "单开门",
    "double_leaf_door": "双开门",
    "unequal_leaf_double_door": "子母门",
    "other_door": "其他门",
    "elevator": "电梯",
    "stairs": "楼梯",
    "sink": "水槽",
    "urinal": "小便池",
    "toilet": "马桶",
    "bathtub": "浴缸",
    "squat_toilet": "蹲便器",
    "other_plumbing_fixture": "其他洁具设备",
    "drain": "排水管沟及地漏",
    "table": "桌子",
    "chair": "椅子",
    "bed": "床",
    "sofa": "沙发",
    "opening": "洞口",
    "glass": "窗与玻璃幕墙",
    "wall": "墙体",
    "concrete_column": "混凝土及组合柱",
    "steel_column": "钢柱",
    "concrete_beam": "混凝土梁",
    "steel_beam": "钢梁",
    "parking_space": "停车位",
    "foundation": "结构基础",
    "pile": "桩",
    "rebar": "钢筋",
    "fire_hydrant": "消防栓",
    "annotation": "通用标注",
    "": "图框/辅助线",
}

CLASS_COLORS: Dict[str, str] = {
    "grid": "#e11d48",
    "wall": "#1d4ed8",
    "glass": "#06b6d4",
    "single_leaf_door": "#16a34a",
    "double_leaf_door": "#15803d",
    "unequal_leaf_double_door": "#22c55e",
    "other_door": "#4ade80",
    "concrete_column": "#7c3aed",
    "steel_column": "#9333ea",
    "concrete_beam": "#ea580c",
    "steel_beam": "#c2410c",
    "stairs": "#d97706",
    "elevator": "#be123c",
    "foundation": "#854d0e",
    "pile": "#a16207",
    "rebar": "#dc2626",
    "parking_space": "#0284c7",
    "opening": "#64748b",
    "toilet": "#0d9488",
    "sink": "#14b8a6",
    "bathtub": "#2dd4bf",
    "urinal": "#0f766e",
    "squat_toilet": "#115e59",
    "other_plumbing_fixture": "#0891b2",
    "drain": "#0e7490",
    "table": "#a855f7",
    "chair": "#c084fc",
    "bed": "#ec4899",
    "sofa": "#f472b6",
    "fire_hydrant": "#ef4444",
    "annotation": "#6366f1",
    "": "#334155",
}

# Official Race 532537 scoring weights & tolerances
SCORING_WEIGHTS: Dict[str, float] = {
    "vector_f1": 0.40,
    "semantic_f1": 0.30,
    "render_f1": 0.20,
    "text_f1": 0.10,
}

GEOM_TOL_PX: float = 4.0
TEXT_CENTER_TOL_RATIO: float = 0.5
TEXT_SIZE_MIN_RATIO: float = 0.5
TEXT_SIZE_MAX_RATIO: float = 2.0
TEXT_ANGLE_TOL_DEG: float = 30.0


def normalize_engineering_text(text: str) -> str:
    """Normalize engineering symbols per Race 532537 rules (e.g. 6B25 == 6Φ25)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).strip()
    # Replace rebar / diameter equivalent glyphs with canonical 'Φ'
    s = re.sub(r"%%[cC]", "Φ", s)
    s = s.replace("φ", "Φ").replace("ϕ", "Φ").replace("Ø", "Φ").replace("ø", "Φ")
    s = s.replace("⌀", "Φ")
    # Official example: 6B25 <-> 6Φ25 (rebar grade/diameter shorthand between digits)
    s = re.sub(r"(?<=\d)[Bb](?=\d)", "Φ", s)
    # Normalize minus/dash/multiplication variants
    s = s.replace("－", "-").replace("—", "-").replace("–", "-")
    s = s.replace("×", "x").replace("X", "x")
    # Remove spaces for character-level comparison
    s = re.sub(r"\s+", "", s)
    return s.upper().replace("Φ", "Φ")


@dataclass
class LinePrim:
    """Straight line primitive corresponding to SVG <line>."""

    x1: float
    y1: float
    x2: float
    y2: float
    semantic: Optional[str] = None
    stroke_width: float = 1.5
    is_dashed_part: bool = False
    from_solid: bool = False

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def midpoint(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def angle_rad(self) -> float:
        """Orientation in [0, pi)."""
        ang = math.atan2(self.y2 - self.y1, self.x2 - self.x1) % math.pi
        return ang

    @property
    def angle_deg(self) -> float:
        return math.degrees(self.angle_rad)

    def sample_points(self, step: float = 1.0) -> np.ndarray:
        """Sample points uniformly along the segment at ~step pixel intervals."""
        length = self.length
        n = max(2, int(math.ceil(length / max(step, 0.25))) + 1)
        t = np.linspace(0.0, 1.0, n, dtype=np.float64)
        xs = self.x1 + t * (self.x2 - self.x1)
        ys = self.y1 + t * (self.y2 - self.y1)
        return np.column_stack((xs, ys))


def svg_arc_to_center(
    x1: float,
    y1: float,
    r: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> Tuple[float, float, float, float, float]:
    """Convert W3C SVG constant-radius circular arc to (cx, cy, r_eff, start_ang, delta_ang).

    Follows W3C SVG 1.1 Implementation Notes F.6.5 with rx == ry == r and phi == 0.
    """
    dx = 0.5 * (x1 - x2)
    dy = 0.5 * (y1 - y2)
    d2 = dx * dx + dy * dy
    if d2 < 1e-12:
        return (x1, y1, max(r, 0.0), 0.0, 0.0)
    r_eff = max(abs(r), math.sqrt(d2))
    num = max(0.0, r_eff * r_eff - d2)
    coef = math.sqrt(num / d2)
    if bool(large_arc) == bool(sweep):
        coef = -coef
    cx_p = coef * dy
    cy_p = -coef * dx
    cx = cx_p + 0.5 * (x1 + x2)
    cy = cy_p + 0.5 * (y1 + y2)

    start_ang = math.atan2(y1 - cy, x1 - cx)
    end_ang = math.atan2(y2 - cy, x2 - cx)
    delta = end_ang - start_ang
    if sweep == 1:
        while delta <= 0:
            delta += 2.0 * math.pi
        if large_arc == 0 and delta > math.pi + 1e-6:
            delta -= 2.0 * math.pi
    else:
        while delta >= 0:
            delta -= 2.0 * math.pi
        if large_arc == 0 and delta < -math.pi - 1e-6:
            delta += 2.0 * math.pi
    return (cx, cy, r_eff, start_ang, delta)


@dataclass
class ArcPrim:
    """Single constant-radius circular arc corresponding to SVG <path d='M x1 y1 A r r 0 laf sf x2 y2'/>."""

    x1: float
    y1: float
    x2: float
    y2: float
    r: float
    large_arc: int
    sweep: int
    semantic: Optional[str] = None
    stroke_width: float = 1.5

    def center_params(self) -> Tuple[float, float, float, float, float]:
        return svg_arc_to_center(
            self.x1, self.y1, self.r, self.large_arc, self.sweep, self.x2, self.y2
        )

    @property
    def center(self) -> Tuple[float, float]:
        cx, cy, _, _, _ = self.center_params()
        return (cx, cy)

    @property
    def sweep_deg(self) -> float:
        _, _, _, _, delta = self.center_params()
        return abs(math.degrees(delta))

    @property
    def length(self) -> float:
        _, _, r_eff, _, delta = self.center_params()
        return abs(delta) * r_eff

    def to_path_d(self) -> str:
        return (
            f"M {self.x1:.2f} {self.y1:.2f} "
            f"A {self.r:.2f} {self.r:.2f} 0 {int(self.large_arc)} {int(self.sweep)} "
            f"{self.x2:.2f} {self.y2:.2f}"
        )

    def sample_points(self, step: float = 1.0) -> np.ndarray:
        cx, cy, r_eff, start_ang, delta = self.center_params()
        arc_len = abs(delta) * r_eff
        n = max(4, int(math.ceil(arc_len / max(step, 0.25))) + 1)
        angles = np.linspace(start_ang, start_ang + delta, n, dtype=np.float64)
        xs = cx + r_eff * np.cos(angles)
        ys = cy + r_eff * np.sin(angles)
        return np.column_stack((xs, ys))


@dataclass
class CirclePrim:
    """Full circle primitive corresponding to SVG <circle>."""

    cx: float
    cy: float
    r: float
    semantic: Optional[str] = None
    stroke_width: float = 1.5

    @property
    def length(self) -> float:
        return 2.0 * math.pi * self.r

    def sample_points(self, step: float = 1.0) -> np.ndarray:
        circ = max(1.0, self.length)
        n = max(16, int(math.ceil(circ / max(step, 0.25))))
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
        xs = self.cx + self.r * np.cos(angles)
        ys = self.cy + self.r * np.sin(angles)
        return np.column_stack((xs, ys))


@dataclass
class TextPrim:
    """Editable text primitive corresponding to SVG <text>."""

    x: float
    y: float
    text: str
    font_size: float
    angle_deg: float = 0.0
    semantic: Optional[str] = None
    bbox: Optional[Tuple[float, float, float, float]] = None  # (xmin, ymin, xmax, ymax)

    def character_boxes(self) -> List[Tuple[str, float, float, float, float]]:
        """Decompose string into normalized characters with (char, cx, cy, font_size, angle_deg).

        Uses bbox if available, otherwise estimates character centers from SVG baseline (x, y)
        and font_size along angle_deg.
        """
        norm = normalize_engineering_text(self.text)
        if not norm:
            return []
        n = len(norm)
        ang_rad = math.radians(self.angle_deg)
        cos_a = math.cos(ang_rad)
        sin_a = math.sin(ang_rad)
        # Approximate advance width per character (~0.62 * font_size for ASCII, ~0.95 for CJK)
        advances = [
            0.95 * self.font_size if ord(ch) > 127 else 0.62 * self.font_size
            for ch in norm
        ]
        total_adv = sum(advances)
        if self.bbox is not None:
            xmin, ymin, xmax, ymax = self.bbox
            if abs(self.angle_deg) < 45.0:
                span = max(xmax - xmin, 1.0)
                cy0 = 0.5 * (ymin + ymax)
                scale = span / max(total_adv, 1e-6)
                pos = xmin
                out = []
                for ch, adv in zip(norm, advances):
                    w_ch = adv * scale
                    out.append((ch, pos + 0.5 * w_ch, cy0, self.font_size, self.angle_deg))
                    pos += w_ch
                return out
            else:
                # Vertical text (-90 deg reads bottom-to-top, +90 deg reads top-to-bottom)
                span = max(ymax - ymin, 1.0)
                cx0 = 0.5 * (xmin + xmax)
                scale = span / max(total_adv, 1e-6)
                out = []
                if self.angle_deg < 0:
                    pos = ymax
                    for ch, adv in zip(norm, advances):
                        h_ch = adv * scale
                        out.append((ch, cx0, pos - 0.5 * h_ch, self.font_size, self.angle_deg))
                        pos -= h_ch
                else:
                    pos = ymin
                    for ch, adv in zip(norm, advances):
                        h_ch = adv * scale
                        out.append((ch, cx0, pos + 0.5 * h_ch, self.font_size, self.angle_deg))
                        pos += h_ch
                return out

        # No bbox: project from SVG baseline origin (x, y)
        # In SVG, baseline is near bottom of glyphs, so center is shifted -0.35 * font_size along local up vector
        up_x = sin_a
        up_y = -cos_a
        offset = 0.0
        out = []
        for ch, adv in zip(norm, advances):
            cx = self.x + (offset + 0.5 * adv) * cos_a + 0.35 * self.font_size * up_x
            cy = self.y + (offset + 0.5 * adv) * sin_a + 0.35 * self.font_size * up_y
            out.append((ch, cx, cy, self.font_size, self.angle_deg))
            offset += adv
        return out


@dataclass
class VectorDrawing:
    """Complete reconstructed or reference engineering drawing."""

    width: int
    height: int
    lines: List[LinePrim] = field(default_factory=list)
    arcs: List[ArcPrim] = field(default_factory=list)
    circles: List[CirclePrim] = field(default_factory=list)
    texts: List[TextPrim] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def primitive_count(self) -> int:
        return len(self.lines) + len(self.arcs) + len(self.circles) + len(self.texts)

    def semantic_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for p in list(self.lines) + list(self.arcs) + list(self.circles):
            key = p.semantic or ""
            counts[key] = counts.get(key, 0) + 1
        return counts
