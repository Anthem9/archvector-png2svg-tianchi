"""Parser for optional Tianchi Race 532537 case instruction.md metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Set

from .spec import CLASS_ZH_NAMES, OFFICIAL_30_CLASSES


@dataclass
class InstructionContext:
    """Structured engineering context parsed from case instruction.md."""

    discipline: str = "general"  # "architecture" | "structure" | "general"
    drawing_type: str = "general"  # "floor_plan" | "beam_plan" | "foundation_plan" | "garage_plan" | "general"
    scale_denom: Optional[int] = None
    hinted_classes: Set[str] = field(default_factory=set)
    raw_text: str = ""


def parse_instruction_md(path: Optional[Path]) -> InstructionContext:
    """Parse optional instruction.md to extract discipline and semantic priors.

    Never hardcodes geometry; strictly extracts domain hints (e.g. architectural vs
    structural plan, scale, mentioned engineering component classes).
    """
    ctx = InstructionContext()
    if path is None or not Path(path).is_file():
        return ctx

    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    ctx.raw_text = text
    lower = text.lower()

    # Scale detection (e.g. 1:100, 1:50, 1：100)
    m_scale = re.search(r"1\s*[:：]\s*(\d{2,4})", text)
    if m_scale:
        try:
            ctx.scale_denom = int(m_scale.group(1))
        except ValueError:
            pass

    # Discipline & drawing type detection
    struct_score = sum(
        1 for kw in ("结构", "梁平法", "配筋", "基础", "桩位", "承台", "柱平法", "structure", "structural", "rebar", "foundation")
        if kw in lower
    )
    arch_score = sum(
        1 for kw in ("建筑", "平面图", "首层", "标准层", "门窗", "地库", "车库", "architecture", "architectural", "floor plan")
        if kw in lower
    )

    if struct_score > arch_score:
        ctx.discipline = "structure"
    elif arch_score > 0:
        ctx.discipline = "architecture"

    if any(kw in lower for kw in ("基础", "承台", "桩", "foundation", "pile")):
        ctx.drawing_type = "foundation_plan"
    elif any(kw in lower for kw in ("梁", "配筋", "beam", "rebar")):
        ctx.drawing_type = "beam_plan"
    elif any(kw in lower for kw in ("车库", "停车", "地库", "parking", "garage")):
        ctx.drawing_type = "garage_plan"
    elif any(kw in lower for kw in ("平面", "floor", "建筑")):
        ctx.drawing_type = "floor_plan"

    # Detect explicitly mentioned official classes (English token or Chinese name)
    for cls in OFFICIAL_30_CLASSES:
        zh = CLASS_ZH_NAMES.get(cls, "")
        if cls in lower or (zh and zh in text):
            ctx.hinted_classes.add(cls)

    return ctx
