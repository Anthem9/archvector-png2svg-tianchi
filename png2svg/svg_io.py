"""Strict Tianchi Race 532537 SVG writer, parser, compliance validator, and flat ZIP validator."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape

from .spec import (
    ALL_VALID_SEMANTIC_CLASSES,
    CLASS_COLORS,
    SVG_NAMESPACE,
    ArcPrim,
    CirclePrim,
    LinePrim,
    TextPrim,
    VectorDrawing,
)

_ARC_D_RE = re.compile(
    r"^\s*M\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*"
    r"A\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s+"
    r"([+-]?\d+(?:\.\d+)?)\s+([01])\s*[,\s]\s*([01])\s+"
    r"([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*$"
)

_ROTATE_RE = re.compile(
    r"rotate\(\s*([+-]?\d+(?:\.\d+)?)(?:[\s,]+([+-]?\d+(?:\.\d+)?)[\s,]+([+-]?\d+(?:\.\d+)?))?\s*\)"
)

_FORBIDDEN_TAGS = frozenset(
    {"image", "rect", "polyline", "polygon", "ellipse", "use", "script", "foreignObject"}
)


def _fmt(v: float) -> str:
    s = f"{v:.2f}"
    if s.endswith(".00"):
        return s[:-3]
    if s.endswith("0"):
        return s[:-1]
    return s


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def serialize_svg(drawing: VectorDrawing, colorize_semantics: bool = False) -> str:
    """Serialize a VectorDrawing to strict Race 532537 compliant SVG XML string."""
    w = int(drawing.width)
    h = int(drawing.height)
    out: List[str] = [
        f'<svg xmlns="{SVG_NAMESPACE}" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" stroke="black" stroke-width="1.5" fill="none">'
    ]

    for ln in drawing.lines:
        x1 = _clamp(ln.x1, 0.0, float(w))
        y1 = _clamp(ln.y1, 0.0, float(h))
        x2 = _clamp(ln.x2, 0.0, float(w))
        y2 = _clamp(ln.y2, 0.0, float(h))
        if math.hypot(x2 - x1, y2 - y1) < 0.5:
            continue
        attrs = [
            f'x1="{_fmt(x1)}"',
            f'y1="{_fmt(y1)}"',
            f'x2="{_fmt(x2)}"',
            f'y2="{_fmt(y2)}"',
        ]
        if ln.semantic and ln.semantic in ALL_VALID_SEMANTIC_CLASSES:
            attrs.append(f'data-semantic-name="{ln.semantic}"')
        if colorize_semantics:
            col = CLASS_COLORS.get(ln.semantic or "", "#334155")
            attrs.append(f'stroke="{col}"')
        out.append("  <line " + " ".join(attrs) + "/>")

    for arc in drawing.arcs:
        x1 = _clamp(arc.x1, 0.0, float(w))
        y1 = _clamp(arc.y1, 0.0, float(h))
        x2 = _clamp(arc.x2, 0.0, float(w))
        y2 = _clamp(arc.y2, 0.0, float(h))
        chord = math.hypot(x2 - x1, y2 - y1)
        if chord < 0.5:
            continue
        r = max(arc.r, 0.5 * chord + 0.01)
        d_str = (
            f"M {_fmt(x1)} {_fmt(y1)} "
            f"A {_fmt(r)} {_fmt(r)} 0 {int(arc.large_arc)} {int(arc.sweep)} "
            f"{_fmt(x2)} {_fmt(y2)}"
        )
        attrs = [f'd="{d_str}"']
        if arc.semantic and arc.semantic in ALL_VALID_SEMANTIC_CLASSES:
            attrs.append(f'data-semantic-name="{arc.semantic}"')
        if colorize_semantics:
            col = CLASS_COLORS.get(arc.semantic or "", "#334155")
            attrs.append(f'stroke="{col}"')
        out.append("  <path " + " ".join(attrs) + "/>")

    for c in drawing.circles:
        if c.r < 0.5:
            continue
        cx = _clamp(c.cx, 0.0, float(w))
        cy = _clamp(c.cy, 0.0, float(h))
        attrs = [f'cx="{_fmt(cx)}"', f'cy="{_fmt(cy)}"', f'r="{_fmt(c.r)}"']
        if c.semantic and c.semantic in ALL_VALID_SEMANTIC_CLASSES:
            attrs.append(f'data-semantic-name="{c.semantic}"')
        if colorize_semantics:
            col = CLASS_COLORS.get(c.semantic or "", "#334155")
            attrs.append(f'stroke="{col}"')
        out.append("  <circle " + " ".join(attrs) + "/>")

    for t in drawing.texts:
        txt = (t.text or "").strip()
        if not txt:
            continue
        tx = _clamp(t.x, 0.0, float(w))
        ty = _clamp(t.y, 0.0, float(h))
        fs = max(4.0, float(t.font_size))
        attrs = [
            f'x="{_fmt(tx)}"',
            f'y="{_fmt(ty)}"',
            f'font-size="{_fmt(fs)}"',
            'fill="black"',
            'stroke="none"',
        ]
        if abs(t.angle_deg) > 0.5:
            attrs.append(f'transform="rotate({_fmt(t.angle_deg)} {_fmt(tx)} {_fmt(ty)})"')
        if t.semantic and t.semantic in ALL_VALID_SEMANTIC_CLASSES:
            attrs.append(f'data-semantic-name="{t.semantic}"')
        out.append("  <text " + " ".join(attrs) + f">{escape(txt)}</text>")

    out.append("</svg>\n")
    return "\n".join(out)


def write_svg(
    drawing: VectorDrawing,
    output_path: Union[str, Path],
    colorize_semantics: bool = False,
) -> Path:
    """Write a VectorDrawing to an SVG file."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(serialize_svg(drawing, colorize_semantics=colorize_semantics), encoding="utf-8")
    return p


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _parse_float_px(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = val.strip().lower().removesuffix("px")
    try:
        return float(s)
    except ValueError:
        return None


def parse_svg_text(svg_text: str) -> VectorDrawing:
    """Parse a Race 532537 SVG XML string into a VectorDrawing.

    Per official rules: geometry groups with `transform` are ignored as a whole;
    text rotation is read strictly from the `transform` attribute directly on `<text>`.
    """
    root = ET.fromstring(svg_text)
    w = int(round(_parse_float_px(root.attrib.get("width")) or 0))
    h = int(round(_parse_float_px(root.attrib.get("height")) or 0))
    vb = root.attrib.get("viewBox", "")
    if (w == 0 or h == 0) and vb:
        parts = [float(p) for p in re.split(r"[\s,]+", vb.strip()) if p]
        if len(parts) == 4:
            w = int(round(parts[2]))
            h = int(round(parts[3]))

    lines: List[LinePrim] = []
    arcs: List[ArcPrim] = []
    circles: List[CirclePrim] = []
    texts: List[TextPrim] = []

    def _walk(elem: ET.Element, inherited_sem: Optional[str] = None) -> None:
        tag = _strip_ns(elem.tag)
        # Official rule: geometry groups with transform are ignored as a whole
        if tag == "g":
            if elem.attrib.get("transform"):
                return
            g_sem = elem.attrib.get("data-semantic-name") or inherited_sem
            for child in elem:
                _walk(child, g_sem)
            return

        sem = elem.attrib.get("data-semantic-name") or inherited_sem
        if sem is not None and sem.strip() == "":
            sem = None

        if tag == "line":
            try:
                x1 = float(elem.attrib["x1"])
                y1 = float(elem.attrib["y1"])
                x2 = float(elem.attrib["x2"])
                y2 = float(elem.attrib["y2"])
                lines.append(LinePrim(x1=x1, y1=y1, x2=x2, y2=y2, semantic=sem))
            except (KeyError, ValueError):
                pass
        elif tag == "path":
            d = elem.attrib.get("d", "")
            m = _ARC_D_RE.match(d)
            if m:
                x1, y1, rx, ry, rot, laf, sf, x2, y2 = [float(g) for g in m.groups()]
                if abs(rx - ry) <= max(0.5, 0.02 * max(rx, ry, 1.0)) and abs(rot) < 1e-3:
                    arcs.append(
                        ArcPrim(
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            r=0.5 * (rx + ry),
                            large_arc=int(laf),
                            sweep=int(sf),
                            semantic=sem,
                        )
                    )
        elif tag == "circle":
            try:
                cx = float(elem.attrib["cx"])
                cy = float(elem.attrib["cy"])
                r = float(elem.attrib["r"])
                if r > 0:
                    circles.append(CirclePrim(cx=cx, cy=cy, r=r, semantic=sem))
            except (KeyError, ValueError):
                pass
        elif tag == "text":
            txt = "".join(elem.itertext()).strip()
            if txt:
                try:
                    tx = float(elem.attrib.get("x", "0"))
                    ty = float(elem.attrib.get("y", "0"))
                    fs = _parse_float_px(elem.attrib.get("font-size")) or 16.0
                    # Ignore text whose transform is only in style/CSS per official spec
                    style_attr = elem.attrib.get("style", "")
                    if "transform" in style_attr.lower() and not elem.attrib.get("transform"):
                        return
                    ang = 0.0
                    tf = elem.attrib.get("transform", "")
                    if tf:
                        rm = _ROTATE_RE.search(tf)
                        if rm:
                            ang = float(rm.group(1))
                    texts.append(TextPrim(x=tx, y=ty, text=txt, font_size=fs, angle_deg=ang, semantic=sem))
                except ValueError:
                    pass
        else:
            for child in elem:
                _walk(child, sem)

    for child in root:
        _walk(child, None)

    return VectorDrawing(width=w, height=h, lines=lines, arcs=arcs, circles=circles, texts=texts)


def read_svg(svg_path: Union[str, Path]) -> VectorDrawing:
    """Load and parse a Race 532537 SVG file."""
    return parse_svg_text(Path(svg_path).read_text(encoding="utf-8"))


def validate_svg_compliance(
    svg_source: Union[str, Path],
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    is_raw_xml: bool = False,
) -> Tuple[bool, List[str], Dict[str, int]]:
    """Validate an SVG against every Race 532537 whole-problem & per-primitive rule."""
    errors: List[str] = []
    stats: Dict[str, int] = {"line": 0, "path": 0, "circle": 0, "text": 0}

    try:
        xml_text = str(svg_source) if is_raw_xml else Path(svg_source).read_text(encoding="utf-8")
    except Exception as exc:
        return (False, [f"Failed to read SVG: {exc}"], stats)

    # Disqualifying external resource check
    lower_xml = xml_text.lower()
    if "data:image" in lower_xml or "xlink:href" in lower_xml:
        errors.append("Forbidden external/embedded resource reference detected")
    # Allow only the standard SVG namespace URL
    for m in re.finditer(r"https?://[^\s\"'<>]+", xml_text):
        url = m.group(0)
        if url != SVG_NAMESPACE:
            errors.append(f"Forbidden external URL reference: {url}")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return (False, [f"XML parse error (0-score disqualifier): {exc}"], stats)

    # Check SVG namespace on root
    if root.tag != f"{{{SVG_NAMESPACE}}}svg":
        errors.append(f"Root element missing xmlns=\"{SVG_NAMESPACE}\" (got {root.tag})")

    # Check canvas width, height, and viewBox match
    w = _parse_float_px(root.attrib.get("width"))
    h = _parse_float_px(root.attrib.get("height"))
    vb = root.attrib.get("viewBox", "")
    if w is None or h is None or w <= 0 or h <= 0:
        errors.append("Root <svg> missing valid positive width/height")
    if not vb:
        errors.append("Root <svg> missing viewBox")
    else:
        parts = [float(p) for p in re.split(r"[\s,]+", vb.strip()) if p]
        if len(parts) != 4 or abs(parts[0]) > 1e-3 or abs(parts[1]) > 1e-3:
            errors.append(f"viewBox must start at 0 0 (got '{vb}')")
        elif w is not None and h is not None and (abs(parts[2] - w) > 0.5 or abs(parts[3] - h) > 0.5):
            errors.append(f"viewBox dimensions '{vb}' do not match width={w}, height={h}")

    if expected_width is not None and w is not None and abs(w - expected_width) > 0.5:
        errors.append(f"Canvas width {w} != input PNG width {expected_width}")
    if expected_height is not None and h is not None and abs(h - expected_height) > 0.5:
        errors.append(f"Canvas height {h} != input PNG height {expected_height}")

    # Inspect every element
    for elem in root.iter():
        if elem is root:
            continue
        tag = _strip_ns(elem.tag)
        if tag in _FORBIDDEN_TAGS:
            errors.append(f"Forbidden SVG element <{tag}> (only line, single-arc path, circle, text allowed)")
            continue
        if tag == "g" and elem.attrib.get("transform"):
            errors.append("Geometry <g> group has transform attribute (ignored by official evaluator)")
        sem = elem.attrib.get("data-semantic-name")
        if sem is not None and sem != "" and sem not in ALL_VALID_SEMANTIC_CLASSES:
            errors.append(f"Invalid data-semantic-name='{sem}'")

        if tag in stats:
            stats[tag] += 1
        if tag == "path":
            d = elem.attrib.get("d", "")
            m = _ARC_D_RE.match(d)
            if not m:
                errors.append(f"<path> d='{d[:60]}' is not a single constant-radius circular arc")
            else:
                rx, ry, rot = float(m.group(3)), float(m.group(4)), float(m.group(5))
                if abs(rx - ry) > max(0.5, 0.02 * max(rx, ry, 1.0)) or abs(rot) > 1e-3:
                    errors.append(f"<path> arc must have equal radii rx==ry and rotation=0 (got d='{d[:60]}')")
        if tag == "text":
            style = elem.attrib.get("style", "")
            if "transform" in style.lower():
                errors.append("<text> uses CSS style transform (must use transform attribute directly)")

    return (len(errors) == 0, errors, stats)


def validate_submission_zip(
    zip_path: Union[str, Path],
    expected_ids: Optional[Sequence[str]] = None,
    expected_dims: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Tuple[bool, List[str], Dict[str, object]]:
    """Validate flat Tianchi Race 532537 submission ZIP (e.g. 001.svg..020.svg at root)."""
    errors: List[str] = []
    zp = Path(zip_path)
    if not zp.is_file():
        return (False, [f"Submission ZIP not found: {zp}"], {})

    members: List[str] = []
    per_file_stats: Dict[str, Dict[str, int]] = {}

    try:
        with zipfile.ZipFile(zp, "r") as zf:
            infos = zf.infolist()
            for info in infos:
                name = info.filename
                if info.is_dir() or "/" in name or "\\" in name:
                    errors.append(f"Non-flat ZIP entry forbidden by Tianchi spec: '{name}'")
                    continue
                if not name.endswith(".svg"):
                    errors.append(f"Unexpected non-SVG file in ZIP root: '{name}'")
                    continue
                members.append(name)
                case_id = name[:-4]
                exp_w, exp_h = (expected_dims or {}).get(case_id, (None, None))
                xml_text = zf.read(name).decode("utf-8", errors="strict")
                ok, errs, stats = validate_svg_compliance(
                    xml_text, expected_width=exp_w, expected_height=exp_h, is_raw_xml=True
                )
                per_file_stats[name] = stats
                if not ok:
                    for e in errs[:5]:
                        errors.append(f"{name}: {e}")
    except zipfile.BadZipFile as exc:
        return (False, [f"Corrupt ZIP archive: {exc}"], {})

    if expected_ids is not None:
        expected_names = {f"{cid}.svg" for cid in expected_ids}
        actual_names = set(members)
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        if missing:
            errors.append(f"Missing expected SVG files in ZIP: {missing}")
        if extra:
            errors.append(f"Unexpected extra SVG files in ZIP: {extra}")

    summary: Dict[str, object] = {
        "zip_file": zp.name,
        "svg_count": len(members),
        "flat_root_ok": not any("Non-flat" in e for e in errors),
        "per_file_stats": per_file_stats,
    }
    return (len(errors) == 0, errors, summary)
