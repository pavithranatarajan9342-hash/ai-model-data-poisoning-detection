"""PDF (ReportLab) and safe CSV report generators."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import Config


def _csv_safe(value: Any) -> str:
    """Neutralize spreadsheet formula injection characters in CSV exports."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def generate_csv_report(
    output_path: Path,
    analysis_row: Dict[str, Any],
    flagged_rows: List[Dict[str, Any]],
    evaluation_row: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write structured CSV report with summary, risk info, eval metrics, and flagged records."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = json.loads(analysis_row["summary_json"]) if isinstance(analysis_row["summary_json"], str) else analysis_row["summary_json"]

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["SECTION", "METRIC", "VALUE"])
        writer.writerow(["Project", "Application Name", Config.APP_NAME])
        writer.writerow(["Dataset", "Filename", _csv_safe(analysis_row["original_name"])])
        writer.writerow(["Dataset", "Analysis Date (UTC)", _csv_safe(analysis_row["created_at"])])
        writer.writerow(["Dataset", "Target Column", _csv_safe(analysis_row.get("target_column") or "None (Unsupervised)")])
        writer.writerow(["Detection Summary", "Total Records", analysis_row["total_records"]])
        writer.writerow(["Detection Summary", "Normal Records", analysis_row["normal_records"]])
        writer.writerow(["Detection Summary", "Suspicious Records", analysis_row["suspicious_records"]])
        writer.writerow(["Detection Summary", "Suspicious Percentage (%)", analysis_row["suspicious_pct"]])
        writer.writerow(["Detection Summary", "Risk Classification", analysis_row["risk_level"]])
        writer.writerow(["Detection Summary", "Average Suspiciousness Score", analysis_row["overall_score"]])
        for det, cnt in summary.get("detector_hits", {}).items():
            writer.writerow(["Detector Hits", det, cnt])

        if evaluation_row:
            base_m = json.loads(evaluation_row["baseline_metrics_json"])
            filt_m = json.loads(evaluation_row["filtered_metrics_json"])
            writer.writerow(["Model Evaluation", "Model", evaluation_row["model_name"]])
            writer.writerow(["Model Evaluation", "Excluded From Train", evaluation_row["excluded_count"]])
            for metric in ("accuracy", "precision", "recall", "f1_score"):
                writer.writerow(["Model Evaluation", f"Baseline {metric} (%)", base_m.get(metric)])
                writer.writerow(["Model Evaluation", f"Filtered {metric} (%)", filt_m.get(metric)])

        writer.writerow(["Disclaimer", "Note", Config.SCIENTIFIC_DISCLAIMER])
        writer.writerow([])
        writer.writerow(
            [
                "ROW_INDEX",
                "SUSPICIOUS_SCORE",
                "SEVERITY",
                "USER_DECISION",
                "DETECTORS",
                "REASONS",
                "RECORD_DATA_JSON",
            ]
        )
        for row in flagged_rows:
            detectors = json.loads(row["detectors_json"]) if isinstance(row["detectors_json"], str) else row["detectors_json"]
            writer.writerow(
                [
                    row["row_index"],
                    row["suspicious_score"],
                    row["severity"],
                    row["user_decision"],
                    _csv_safe(", ".join(detectors)),
                    _csv_safe(row["reasons_text"]),
                    _csv_safe(row["record_json"]),
                ]
            )
    return path


def generate_pdf_report(
    output_path: Path,
    analysis_row: Dict[str, Any],
    flagged_rows: List[Dict[str, Any]],
    evaluation_row: Optional[Dict[str, Any]] = None,
) -> Path:
    """Generate a clean, professional cybersecurity PDF report using ReportLab."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = json.loads(analysis_row["summary_json"]) if isinstance(analysis_row["summary_json"], str) else analysis_row["summary_json"]
    prep = summary.get("preprocessing", {})

    navy = colors.HexColor("#0b162c")
    blue = colors.HexColor("#1d4ed8")
    cyan = colors.HexColor("#0891b2")
    light_bg = colors.HexColor("#f1f5f9")
    border_col = colors.HexColor("#cbd5e1")
    text_dark = colors.HexColor("#0f172a")
    text_muted = colors.HexColor("#475569")

    risk_color_map = {
        "Low Risk": colors.HexColor("#059669"),
        "Medium Risk": colors.HexColor("#d97706"),
        "High Risk": colors.HexColor("#dc2626"),
    }
    risk_color = risk_color_map.get(analysis_row["risk_level"], blue)

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"{Config.APP_NAME} - Report #{analysis_row['id']}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], textColor=navy, fontSize=18, leading=22, alignment=0
    )
    subtitle_style = ParagraphStyle(
        "SubTitle", parent=styles["Normal"], textColor=cyan, fontSize=10, spaceAfter=8
    )
    h2_style = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], textColor=navy, fontSize=12.5, spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"], textColor=text_dark, fontSize=9, leading=13
    )
    small_style = ParagraphStyle(
        "SmallCustom", parent=styles["Normal"], textColor=text_muted, fontSize=7.5, leading=10
    )
    warn_style = ParagraphStyle(
        "WarnCustom",
        parent=styles["Normal"],
        textColor=colors.HexColor("#7c2d12"),
        backColor=colors.HexColor("#fff7ed"),
        borderPadding=8,
        fontSize=8.5,
        leading=12,
    )

    elements: List[Any] = []

    elements.append(Paragraph(Config.APP_NAME, title_style))
    elements.append(
        Paragraph(
            f"Dataset Integrity &amp; Anomaly Analysis Report  |  Analysis #{analysis_row['id']}  |  {analysis_row['created_at']} UTC",
            subtitle_style,
        )
    )
    elements.append(HRFlowable(width="100%", thickness=1.5, color=cyan, spaceAfter=10))

    # Executive Summary Table
    elements.append(Paragraph("1. Executive Summary", h2_style))
    exec_data = [
        ["Dataset File", str(analysis_row["original_name"]), "Risk Classification", analysis_row["risk_level"]],
        ["Target Column", str(analysis_row.get("target_column") or "None (Unsupervised)"), "Avg Suspicious Score", f"{analysis_row['overall_score']} / 100"],
        ["Total Records", f"{analysis_row['total_records']:,}", "Normal Records", f"{analysis_row['normal_records']:,}"],
        ["Suspicious Records", f"{analysis_row['suspicious_records']:,}", "Suspicious %", f"{analysis_row['suspicious_pct']}%"],
        ["Missing Cells (Raw)", str(prep.get("missing_before", analysis_row.get("missing_count", 0))), "Duplicate Rows", str(prep.get("duplicate_extra_rows", 0))],
    ]
    exec_table = Table(exec_data, colWidths=[3.8 * cm, 5.2 * cm, 4.1 * cm, 4.6 * cm])
    exec_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), light_bg),
                ("BACKGROUND", (2, 0), (2, -1), light_bg),
                ("TEXTCOLOR", (0, 0), (-1, -1), text_dark),
                ("TEXTCOLOR", (3, 0), (3, 0), risk_color),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(exec_table)
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(f"<b>Important Notice:</b> {Config.SCIENTIFIC_DISCLAIMER}", warn_style))

    # Detector Breakdown
    elements.append(Paragraph("2. Multi-Technique Detection Breakdown", h2_style))
    det_hits = summary.get("detector_hits", {})
    det_rows = [["Detection Technique", "Flagged Records", "Notes"]]
    labels_map = {
        "statistical": ("Statistical Outliers (Z-score / IQR)", "Identifies extreme values outside normal spread"),
        "isolation_forest": ("Isolation Forest", "Global tree-based multivariate anomaly detection"),
        "lof": ("Local Outlier Factor (LOF)", "Local density deviation relative to neighbors"),
        "label_inconsistency": ("Label Inconsistency Analysis", f"Conflicting duplicates: {summary.get('label_conflicts', 0)}"),
        "duplicate_unusual": ("Duplicates & Unusual Patterns", "Exact copies, rare categories, invalid values"),
    }
    for key, (name, note) in labels_map.items():
        det_rows.append([name, str(det_hits.get(key, 0)), note])
    det_table = Table(det_rows, colWidths=[6.2 * cm, 3.0 * cm, 8.5 * cm])
    det_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("ALIGN", (1, 1), (1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(det_table)

    # Model Evaluation Section
    if evaluation_row:
        elements.append(Paragraph("3. Machine Learning Model Evaluation (Leakage-Free Holdout)", h2_style))
        base_m = json.loads(evaluation_row["baseline_metrics_json"])
        filt_m = json.loads(evaluation_row["filtered_metrics_json"])
        elements.append(
            Paragraph(
                f"Model: <b>{evaluation_row['model_name']}</b> &nbsp;|&nbsp; "
                f"Target: <b>{evaluation_row['target_column']}</b> &nbsp;|&nbsp; "
                f"Train/Test Split: <b>{evaluation_row['train_count']} / {evaluation_row['test_count']}</b> &nbsp;|&nbsp; "
                f"User-Approved Excluded (Train Only): <b>{evaluation_row['excluded_count']}</b>",
                body_style,
            )
        )
        elements.append(Spacer(1, 5))
        ev_rows = [["Metric", "Baseline (Before Filtering)", "Filtered (After Approved Exclusion)", "Change (Δ)"]]
        for label, key in [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-Score", "f1_score")]:
            bv = float(base_m.get(key, 0.0))
            fv = float(filt_m.get(key, 0.0))
            delta = fv - bv
            sign = "+" if delta >= 0 else ""
            ev_rows.append([label, f"{bv:.2f}%", f"{fv:.2f}%", f"{sign}{delta:.2f}%"])
        ev_table = Table(ev_rows, colWidths=[4.2 * cm, 4.7 * cm, 5.2 * cm, 3.6 * cm])
        ev_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), blue),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                    ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(ev_table)

    # Top Flagged Records Section
    sec_num = 4 if evaluation_row else 3
    elements.append(Paragraph(f"{sec_num}. Suspicious Record Details (Top {min(40, len(flagged_rows))} of {len(flagged_rows)})", h2_style))
    if not flagged_rows:
        elements.append(Paragraph("No suspicious records exceeded the detection threshold.", body_style))
    else:
        rec_rows = [["Row", "Score", "Severity", "Decision", "Triggered Explanations"]]
        for r in flagged_rows[:40]:
            reason_safe = (
                str(r["reasons_text"])
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            rec_rows.append(
                [
                    str(r["row_index"]),
                    f"{r['suspicious_score']:.1f}",
                    r["severity"],
                    r["user_decision"].replace("_", " "),
                    Paragraph(reason_safe[:260], small_style),
                ]
            )
        rec_table = Table(rec_rows, colWidths=[1.3 * cm, 1.5 * cm, 1.9 * cm, 2.5 * cm, 10.5 * cm], repeatRows=1)
        rec_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 8),
                    ("FONTSIZE", (0, 1), (3, -1), 7.8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_col),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(rec_table)

    elements.append(Spacer(1, 10))
    elements.append(
        Paragraph(
            f"Generated by {Config.APP_NAME} • Human-in-the-loop dataset integrity assessment tool.",
            small_style,
        )
    )
    doc.build(elements)
    return path
