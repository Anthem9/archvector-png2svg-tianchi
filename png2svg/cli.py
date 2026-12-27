"""Command-line interface for ArchVector-PNG2SVG (reconstruct, batch, evaluate, benchmark)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from .evaluator import evaluate_drawing
from .pipeline import reconstruct_drawing, reconstruct_naive_baseline
from .svg_io import read_svg, serialize_svg, validate_submission_zip, validate_svg_compliance, write_svg


def _discover_cases(input_dir: Path) -> List[Tuple[str, Path, Optional[Path]]]:
    """Discover cases in Tianchi nested layout (001/input/drawing.png) or flat layout (001.png)."""
    cases: List[Tuple[str, Path, Optional[Path]]] = []
    # Check nested case directories first
    for sub in sorted(input_dir.iterdir()):
        if not sub.is_dir():
            continue
        candidates = [
            sub / "input" / "drawing.png",
            sub / "drawing.png",
            sub / f"{sub.name}.png",
        ]
        png_path = next((p for p in candidates if p.is_file()), None)
        if png_path is None:
            pngs = sorted((sub / "input").glob("*.png")) if (sub / "input").is_dir() else sorted(sub.glob("*.png"))
            png_path = pngs[0] if pngs else None
        if png_path is not None:
            inst = sub / "instruction.md"
            cases.append((sub.name, png_path, inst if inst.is_file() else None))

    if cases:
        return cases

    # Fallback: flat PNG files directly in input_dir
    for png in sorted(input_dir.glob("*.png")):
        cid = png.stem
        inst = input_dir / f"{cid}.md"
        cases.append((cid, png, inst if inst.is_file() else None))
    return cases


def cmd_reconstruct(args: argparse.Namespace) -> int:
    inp = Path(args.input)
    out = Path(args.output)
    inst = Path(args.instruction) if args.instruction else None

    drawing = reconstruct_drawing(inp, instruction_path=inst, use_tesseract=not args.no_tesseract)
    write_svg(drawing, out)
    ok, errs, stats = validate_svg_compliance(out, expected_width=drawing.width, expected_height=drawing.height)
    print(
        f"[reconstruct] {inp.name} -> {out} | {drawing.width}x{drawing.height} | "
        f"lines={stats['line']} arcs={stats['path']} circles={stats['circle']} texts={stats['text']} | "
        f"elapsed={drawing.metadata.get('elapsed_sec')}s | valid={ok}"
    )
    if not ok:
        for e in errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir)
    output_zip = Path(args.output_zip)
    output_dir = Path(args.output_dir) if args.output_dir else output_zip.parent / f"{output_zip.stem}_svgs"
    output_dir.mkdir(parents=True, exist_ok=True)

    cases = _discover_cases(input_dir)
    if not cases:
        print(f"[batch] No PNG cases found in {input_dir}", file=sys.stderr)
        return 1

    t_all = time.perf_counter()
    expected_ids: List[str] = []
    expected_dims: Dict[str, Tuple[int, int]] = {}

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cid, png_path, inst_path in cases:
            drawing = reconstruct_drawing(png_path, instruction_path=inst_path, use_tesseract=not args.no_tesseract)
            svg_path = output_dir / f"{cid}.svg"
            write_svg(drawing, svg_path)
            # CRITICAL Tianchi rule: write directly to ZIP root (no subdirectories!)
            zf.write(svg_path, arcname=f"{cid}.svg")
            expected_ids.append(cid)
            expected_dims[cid] = (drawing.width, drawing.height)
            print(
                f"  [{cid}] {drawing.width}x{drawing.height} | "
                f"L={len(drawing.lines)} A={len(drawing.arcs)} C={len(drawing.circles)} T={len(drawing.texts)} | "
                f"{drawing.metadata.get('elapsed_sec')}s"
            )

    ok, errs, summary = validate_submission_zip(
        output_zip, expected_ids=expected_ids, expected_dims=expected_dims
    )
    dt = time.perf_counter() - t_all
    print(
        f"[batch] Packed {len(cases)} SVGs into {output_zip.name} in {dt:.2f}s | "
        f"flat_root_ok={summary.get('flat_root_ok')} | compliant={ok}"
    )
    if not ok:
        for e in errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    pred_dir = Path(args.pred_dir)
    ref_dir = Path(args.ref_dir)

    pred_svgs = sorted(pred_dir.glob("*.svg"))
    if not pred_svgs:
        print(f"[evaluate] No .svg files found in {pred_dir}", file=sys.stderr)
        return 1

    results = []
    for p_svg in pred_svgs:
        cid = p_svg.stem
        ref_candidates = [
            ref_dir / cid / "reference.svg",
            ref_dir / f"{cid}.svg",
        ]
        r_svg = next((p for p in ref_candidates if p.is_file()), None)
        if r_svg is None:
            print(f"  [{cid}] WARNING: reference SVG not found, skipping", file=sys.stderr)
            continue
        pred_d = read_svg(p_svg)
        ref_d = read_svg(r_svg)
        res = evaluate_drawing(pred_d, ref_d, case_id=cid)
        results.append(res)
        print(
            f"  [{cid}] Score={res.total_score:6.2f} | "
            f"Vec={res.vector_f1*100:5.1f} Sem={res.semantic_f1*100:5.1f} "
            f"Ren={res.render_f1*100:5.1f} Txt={res.text_f1*100:5.1f}"
        )

    if not results:
        return 1

    mean_score = sum(r.total_score for r in results) / len(results)
    mean_vec = sum(r.vector_f1 for r in results) / len(results)
    mean_sem = sum(r.semantic_f1 for r in results) / len(results)
    mean_ren = sum(r.render_f1 for r in results) / len(results)
    mean_txt = sum(r.text_f1 for r in results) / len(results)
    print(
        f"[evaluate] MEAN ({len(results)} cases): Score={mean_score:6.2f} | "
        f"Vec={mean_vec*100:5.1f} Sem={mean_sem*100:5.1f} "
        f"Ren={mean_ren*100:5.1f} Txt={mean_txt*100:5.1f}"
    )

    if args.report_json:
        report = {
            "cases": [r.to_dict() for r in results],
            "mean": {
                "total_score": round(mean_score, 2),
                "vector_f1": round(mean_vec, 4),
                "semantic_f1": round(mean_sem, 4),
                "render_f1": round(mean_ren, 4),
                "text_f1": round(mean_txt, 4),
            },
        }
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _png_to_data_uri(png_path: Path, max_w: int = 960) -> str:
    img = Image.open(png_path).convert("RGB")
    if img.width > max_w:
        scale = max_w / float(img.width)
        img = img.resize((max_w, int(round(img.height * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .synthetic import generate_synthetic_suite

    bench_dir = Path(args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "pred_svgs"
    base_dir = out_dir / "baseline_svgs"
    pred_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    meta_list = generate_synthetic_suite(bench_dir)
    cases = _discover_cases(bench_dir)

    full_results = []
    base_results = []
    showcase_cases = []
    expected_ids = []
    expected_dims: Dict[str, Tuple[int, int]] = {}

    zip_path = out_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for (cid, png_path, inst_path), meta in zip(cases, meta_list):
            ref_svg_path = bench_dir / cid / "reference.svg"
            ref_d = read_svg(ref_svg_path)

            # Full pipeline
            pred_d = reconstruct_drawing(png_path, instruction_path=inst_path, use_tesseract=not args.no_tesseract)
            p_svg_path = pred_dir / f"{cid}.svg"
            write_svg(pred_d, p_svg_path)
            zf.write(p_svg_path, arcname=f"{cid}.svg")
            expected_ids.append(cid)
            expected_dims[cid] = (pred_d.width, pred_d.height)

            full_res = evaluate_drawing(pred_d, ref_d, case_id=cid)
            full_results.append(full_res)

            # Naive baseline
            base_d = reconstruct_naive_baseline(png_path)
            b_svg_path = base_dir / f"{cid}.svg"
            write_svg(base_d, b_svg_path)
            base_res = evaluate_drawing(base_d, ref_d, case_id=cid)
            base_results.append(base_res)

            print(
                f"  [{cid}] {meta['title']} | "
                f"Full={full_res.total_score:6.2f} (V={full_res.vector_f1*100:4.1f} S={full_res.semantic_f1*100:4.1f} "
                f"R={full_res.render_f1*100:4.1f} T={full_res.text_f1*100:4.1f}) | "
                f"Base={base_res.total_score:6.2f} | "
                f"Delta=+{full_res.total_score - base_res.total_score:5.2f} | "
                f"Time={pred_d.metadata.get('elapsed_sec')}s"
            )

            if args.showcase_json:
                showcase_cases.append(
                    {
                        "case_id": cid,
                        "title": meta["title"],
                        "title_zh": meta["title_zh"],
                        "discipline": meta["discipline"],
                        "width": pred_d.width,
                        "height": pred_d.height,
                        "elapsed_sec": pred_d.metadata.get("elapsed_sec", 0.0),
                        "png_data_uri": _png_to_data_uri(png_path, max_w=960),
                        "pred_svg": serialize_svg(pred_d, colorize_semantics=False),
                        "ref_svg": serialize_svg(ref_d, colorize_semantics=False),
                        "full_metrics": full_res.to_dict(),
                        "baseline_metrics": base_res.to_dict(),
                    }
                )

    zip_ok, zip_errs, zip_summary = validate_submission_zip(
        zip_path, expected_ids=expected_ids, expected_dims=expected_dims
    )

    def _mean(rs, attr):
        return sum(getattr(r, attr) for r in rs) / len(rs)

    summary_report = {
        "cases_count": len(full_results),
        "full_mean": {
            "total_score": round(_mean(full_results, "total_score"), 2),
            "vector_f1": round(_mean(full_results, "vector_f1"), 4),
            "semantic_f1": round(_mean(full_results, "semantic_f1"), 4),
            "render_f1": round(_mean(full_results, "render_f1"), 4),
            "text_f1": round(_mean(full_results, "text_f1"), 4),
        },
        "baseline_mean": {
            "total_score": round(_mean(base_results, "total_score"), 2),
            "vector_f1": round(_mean(base_results, "vector_f1"), 4),
            "semantic_f1": round(_mean(base_results, "semantic_f1"), 4),
            "render_f1": round(_mean(base_results, "render_f1"), 4),
            "text_f1": round(_mean(base_results, "text_f1"), 4),
        },
        "delta_total_score": round(_mean(full_results, "total_score") - _mean(base_results, "total_score"), 2),
        "submission_zip_valid": zip_ok,
        "submission_zip_errors": zip_errs,
        "per_case_full": [r.to_dict() for r in full_results],
        "per_case_baseline": [r.to_dict() for r in base_results],
    }

    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(summary_report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[benchmark] FULL MEAN = {summary_report['full_mean']['total_score']:.2f}/100 "
        f"vs BASELINE = {summary_report['baseline_mean']['total_score']:.2f}/100 "
        f"(+{summary_report['delta_total_score']:.2f} pts) | ZIP valid={zip_ok}"
    )

    if args.showcase_json:
        sc_path = Path(args.showcase_json)
        sc_path.parent.mkdir(parents=True, exist_ok=True)
        sc_payload = {
            "summary": summary_report,
            "cases": showcase_cases,
        }
        sc_path.write_text(json.dumps(sc_payload, ensure_ascii=False), encoding="utf-8")
        print(f"[benchmark] Exported interactive inspector dataset -> {sc_path}")

    return 0 if zip_ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="png2svg",
        description="ArchVector-PNG2SVG: Zero-GPU engineering drawing raster-to-vector CLI for Tianchi Race 532537",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("reconstruct", help="Reconstruct a single PNG engineering drawing to SVG")
    p_rec.add_argument("--input", required=True, help="Input drawing PNG path")
    p_rec.add_argument("--instruction", default=None, help="Optional case instruction.md path")
    p_rec.add_argument("--output", required=True, help="Output SVG file path")
    p_rec.add_argument("--no-tesseract", action="store_true", help="Disable tesseract CLI and use pure-Python OCR fallback")
    p_rec.set_defaults(func=cmd_reconstruct)

    p_bat = sub.add_parser("batch", help="Batch reconstruct dataset directory and package flat Tianchi submission.zip")
    p_bat.add_argument("--input-dir", required=True, help="Directory with 001/input/drawing.png or 001.png cases")
    p_bat.add_argument("--output-zip", required=True, help="Output flat submission ZIP path")
    p_bat.add_argument("--output-dir", default=None, help="Optional directory to keep individual SVG files")
    p_bat.add_argument("--no-tesseract", action="store_true", help="Disable tesseract CLI and use pure-Python OCR fallback")
    p_bat.set_defaults(func=cmd_batch)

    p_ev = sub.add_parser("evaluate", help="Evaluate predicted SVGs against reference SVGs using Race 532537 metric")
    p_ev.add_argument("--pred-dir", required=True, help="Directory of predicted 001.svg.. files")
    p_ev.add_argument("--ref-dir", required=True, help="Directory of reference 001/reference.svg or 001.svg files")
    p_ev.add_argument("--report-json", default=None, help="Optional JSON report output path")
    p_ev.set_defaults(func=cmd_evaluate)

    p_bm = sub.add_parser("benchmark", help="Generate synthetic CAD suite, run full vs baseline ablation, and validate ZIP")
    p_bm.add_argument("--benchmark-dir", required=True, help="Directory to generate synthetic CAD cases")
    p_bm.add_argument("--output-dir", required=True, help="Directory to write predictions, submission.zip, and report")
    p_bm.add_argument("--showcase-json", default=None, help="Optional JSON export for docs/index.html inspector")
    p_bm.add_argument("--no-tesseract", action="store_true", help="Disable tesseract CLI and use pure-Python OCR fallback")
    p_bm.set_defaults(func=cmd_benchmark)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
