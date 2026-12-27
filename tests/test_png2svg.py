"""Automated pytest suite verifying Race 532537 compliance, vectorization accuracy, ablation, and flat ZIP."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from png2svg.cli import main as cli_main
from png2svg.evaluator import compute_text_f1, evaluate_drawing
from png2svg.geometry import fit_circle_algebraic
from png2svg.pipeline import reconstruct_drawing, reconstruct_naive_baseline
from png2svg.preprocess import preprocess_drawing
from png2svg.spec import (
    OFFICIAL_30_CLASSES,
    ArcPrim,
    CirclePrim,
    LinePrim,
    TextPrim,
    VectorDrawing,
    normalize_engineering_text,
)
from png2svg.svg_io import (
    parse_svg_text,
    read_svg,
    serialize_svg,
    validate_submission_zip,
    validate_svg_compliance,
    write_svg,
)
from png2svg.synthetic import (
    build_case_001_residential,
    build_case_002_structural_beams,
    build_case_004_foundation_piles,
    generate_synthetic_suite,
    rasterize_drawing_to_png,
)


def test_official_30_classes_and_text_normalization():
    assert len(OFFICIAL_30_CLASSES) == 30
    assert len(set(OFFICIAL_30_CLASSES)) == 30
    # Official Tianchi Race 532537 equivalence rule: 6B25 == 6Φ25
    assert normalize_engineering_text("6B25") == normalize_engineering_text("6Φ25")
    assert normalize_engineering_text("6%%c25") == normalize_engineering_text("6φ25")
    assert normalize_engineering_text("ＫＬ１") == "KL1"


def test_svg_roundtrip_and_strict_compliance(tmp_path: Path):
    d = VectorDrawing(
        width=800,
        height=600,
        lines=[LinePrim(100, 100, 200, 100, semantic="wall")],
        arcs=[ArcPrim(200, 100, 240, 140, r=40.0, large_arc=0, sweep=1, semantic="single_leaf_door")],
        circles=[CirclePrim(100, 200, 15.0, semantic="annotation")],
        texts=[
            TextPrim(100, 250, "KL1", font_size=24.0, angle_deg=0.0),
            TextPrim(80, 300, "3600", font_size=18.0, angle_deg=-90.0),
        ],
    )
    svg_path = tmp_path / "001.svg"
    write_svg(d, svg_path)
    ok, errs, stats = validate_svg_compliance(svg_path, expected_width=800, expected_height=600)
    assert ok, f"Unexpected compliance errors: {errs}"
    assert stats == {"line": 1, "path": 1, "circle": 1, "text": 2}

    parsed = read_svg(svg_path)
    assert parsed.width == 800 and parsed.height == 600
    assert len(parsed.lines) == 1 and parsed.lines[0].semantic == "wall"
    assert len(parsed.arcs) == 1 and parsed.arcs[0].semantic == "single_leaf_door"
    assert len(parsed.circles) == 1 and parsed.circles[0].semantic == "annotation"
    assert len(parsed.texts) == 2 and abs(parsed.texts[1].angle_deg - (-90.0)) < 0.1


def test_disqualifying_svg_violations_caught():
    # Missing xmlns
    ok, errs, _ = validate_svg_compliance('<svg width="100" height="100" viewBox="0 0 100 100"/>', is_raw_xml=True)
    assert not ok and any("xmlns" in e for e in errs)

    # Forbidden <rect> or <image>
    bad_rect = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><rect x="1" y="1" width="10" height="10"/></svg>'
    ok, errs, _ = validate_svg_compliance(bad_rect, is_raw_xml=True)
    assert not ok and any("Forbidden" in e for e in errs)

    # Dimension mismatch
    good_xml = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"/>'
    ok, errs, _ = validate_svg_compliance(good_xml, expected_width=200, expected_height=100, is_raw_xml=True)
    assert not ok and any("width" in e for e in errs)


def test_flat_submission_zip_rejects_nested_folders(tmp_path: Path):
    good_xml = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"/>'
    bad_zip = tmp_path / "nested.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("results/001.svg", good_xml)
    ok, errs, _ = validate_submission_zip(bad_zip, expected_ids=["001"])
    assert not ok and any("Non-flat" in e for e in errs)

    good_zip = tmp_path / "flat.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("001.svg", good_xml)
    ok, errs, summary = validate_submission_zip(good_zip, expected_ids=["001"], expected_dims={"001": (100, 100)})
    assert ok, f"Flat ZIP should be valid: {errs}"
    assert summary["flat_root_ok"] is True


def test_algebraic_circle_fit_subpixel_accuracy():
    angs = np.linspace(0.0, 0.5 * np.pi, 40)
    cx_t, cy_t, r_t = 215.4, 340.7, 58.2
    pts = np.column_stack((cx_t + r_t * np.cos(angs), cy_t + r_t * np.sin(angs)))
    res = fit_circle_algebraic(pts)
    assert res is not None
    cx, cy, r, rms, mx = res
    assert abs(cx - cx_t) < 0.05
    assert abs(cy - cy_t) < 0.05
    assert abs(r - r_t) < 0.05
    assert rms < 0.05 and mx < 0.1


def test_text_evaluator_official_constraints():
    ref = VectorDrawing(
        width=400,
        height=400,
        texts=[TextPrim(100, 100, "6Φ25", font_size=20.0, angle_deg=0.0)],
    )
    # 6B25 matches 6Φ25 under official normalization!
    pred_ok = VectorDrawing(
        width=400,
        height=400,
        texts=[TextPrim(102, 101, "6B25", font_size=22.0, angle_deg=5.0)],
    )
    f1_ok, _, _ = compute_text_f1(pred_ok, ref)
    assert f1_ok > 0.99

    # Orientation error > 30 deg must NOT match
    pred_rot = VectorDrawing(
        width=400,
        height=400,
        texts=[TextPrim(100, 100, "6Φ25", font_size=20.0, angle_deg=-90.0)],
    )
    f1_rot, _, _ = compute_text_f1(pred_rot, ref)
    assert f1_rot == 0.0


def test_inverted_blueprint_polarity_auto_detection(tmp_path: Path):
    d, solids, _ = build_case_004_foundation_piles()
    png_inv = tmp_path / "dark_blueprint.png"
    rasterize_drawing_to_png(d, png_inv, solid_boxes=solids, inverted=True)
    prep = preprocess_drawing(png_inv)
    assert prep.inverted is True
    assert 0.005 < float(prep.fg_mask.mean()) < 0.25


def test_end_to_end_reconstruct_beats_baseline_and_cli_batch(tmp_path: Path):
    bench_dir = tmp_path / "bench"
    out_dir = tmp_path / "out"
    generate_synthetic_suite(bench_dir)

    # Run CLI batch on generated suite -> flat submission.zip
    zip_path = out_dir / "submission.zip"
    rc = cli_main(["batch", "--input-dir", str(bench_dir), "--output-zip", str(zip_path)])
    assert rc == 0
    ok, errs, summary = validate_submission_zip(
        zip_path, expected_ids=["001", "002", "003", "004", "005", "006"]
    )
    assert ok, f"Batch submission ZIP invalid: {errs}"
    assert summary["svg_count"] == 6

    # Verify full pipeline beats naive baseline decisively on Residential, Structural, and Foundation plans
    for cid in ("001", "002", "004"):
        png_path = bench_dir / cid / "input" / "drawing.png"
        inst_path = bench_dir / cid / "instruction.md"
        ref_d = read_svg(bench_dir / cid / "reference.svg")

        full_d = reconstruct_drawing(png_path, instruction_path=inst_path)
        base_d = reconstruct_naive_baseline(png_path)

        full_res = evaluate_drawing(full_d, ref_d, case_id=cid)
        base_res = evaluate_drawing(base_d, ref_d, case_id=cid)

        assert full_res.vector_f1 >= 0.85, f"Case {cid} vector_f1 too low: {full_res.vector_f1}"
        assert full_res.render_f1 >= 0.90, f"Case {cid} render_f1 too low: {full_res.render_f1}"
        assert full_res.total_score > base_res.total_score + 20.0, (
            f"Case {cid} full ({full_res.total_score:.2f}) did not decisively beat baseline ({base_res.total_score:.2f})"
        )
