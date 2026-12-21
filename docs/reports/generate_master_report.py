"""Generate the consolidated RootLens Experimental Summary Report PDF.

Reads directly from:
  - experiments/feasibility_and_baselines/audit_report.json
  - experiments/feasibility_and_baselines/baseline_per_case.csv
  - experiments/feasibility_and_baselines/baseline_unmatched.csv
  - experiments/feasibility_and_baselines/feas_cases.csv
  - experiments/feasibility_and_baselines/feas_report.txt
  - experiments/lats_rca/lats_per_case.csv
  - experiments/lats_rca/lats_report.txt
  - external/aetherlog/outputs/eval_metrics.json

Outputs:
  - docs/reports/RootLens_Experimental_Summary_Report.pdf
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FEAS_DIR = REPO_ROOT / "experiments" / "feasibility_and_baselines"
LATS_DIR = REPO_ROOT / "experiments" / "lats_rca"
AETHER_METRICS = REPO_ROOT / "external" / "aetherlog" / "outputs" / "eval_metrics.json"
OUT_PDF = Path(__file__).resolve().parent / "RootLens_Experimental_Summary_Report.pdf"

# Palette (clean slate / indigo / emerald / amber / crimson)
NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
INDIGO = "#4338CA"
BLUE = "#2563EB"
TEAL = "#0D9488"
EMERALD = "#059669"
AMBER = "#D97706"
CRIMSON = "#DC2626"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def _make_charts(tmp: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    })

    # 1. Feasibility Tiers Stacked Bar
    feas_df = pd.read_csv(FEAS_DIR / "feas_cases.csv")
    tier_cols = [
        ("A_root_has_no_logs", "A: Root has no logs", "#94A3B8"),
        ("B_silent_nothing_flagged", "B: Silent (nothing flagged)", "#DC2626"),
        ("C_root_silent_others_flagged", "C: Root silent, others flagged", "#D97706"),
        ("D_root_flagged_among_others", "D: Root flagged w/ others", "#2563EB"),
        ("E_root_flagged_alone", "E: Root flagged alone", "#059669"),
    ]
    systems = ["re2ob", "re2ss", "re2tt", "ALL"]
    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=200)
    bottom = np.zeros(len(systems))
    x = np.arange(len(systems))
    for col, label, color in tier_cols:
        vals = []
        for s in systems:
            sub = feas_df if s == "ALL" else feas_df[feas_df["system"] == s]
            vals.append(100.0 * (sub["tier"] == col).sum() / max(1, len(sub)))
        vals_arr = np.array(vals)
        bars = ax.bar(x, vals_arr, bottom=bottom, label=label, color=color, width=0.58, edgecolor="white", linewidth=0.8)
        for idx, v in enumerate(vals_arr):
            if v >= 6.0:
                ax.text(x[idx], bottom[idx] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        bottom += vals_arr
    ax.set_xticks(x)
    ax.set_xticklabels(["re2ob (n=90)", "re2ss (n=90)", "re2tt (n=89)", "ALL (n=269)"], fontsize=9)
    ax.set_ylabel("Share of Cases (%)", fontsize=9, color=SLATE)
    ax.set_ylim(0, 100)
    ax.set_title("Feasibility Tier Distribution Across RCAEval RE2 Systems", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=7.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p1 = tmp / "tiers.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    paths["tiers"] = p1

    # 2. Methods Comparison (Top-1, Top-3, MRR*100)
    methods = [
        ("Random\n(n=243)", 7.2, 21.5, 22.3),
        ("AetherLog\n(n=15)", 6.7, 33.3, 20.0),
        ("learned_lr_loso\n(n=243)", 16.0, 37.9, 33.8),
        ("raw_nov\n(n=243)", 21.8, 38.5, 36.5),
        ("LATS-RCA Clean\n(n=18)", 22.2, 33.3, 28.2),
        ("prior_rootset\n(n=243)", 22.8, 68.3, 49.2),
        ("learned_gb_cv\n(n=243)", 24.3, 63.8, 48.0),
        ("Oracle Heuristic\n(n=243)", 41.7, 74.4, 57.9),
    ]
    labels = [m[0] for m in methods]
    top1 = [m[1] for m in methods]
    top3 = [m[2] for m in methods]
    mrr_pct = [m[3] for m in methods]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=200)
    b1 = ax.bar(x - w, top1, w, label="Top-1 (%)", color=INDIGO)
    b2 = ax.bar(x, top3, w, label="Top-3 (%)", color=TEAL)
    b3 = ax.bar(x + w, mrr_pct, w, label="MRR × 100", color=AMBER)
    ax.axhspan(14, 38, color="#EEF2FF", alpha=0.55, zorder=0, label="Realistic logs-only Top-1 range (14%–38%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Score (%)", fontsize=9, color=SLATE)
    ax.set_ylim(0, 88)
    ax.set_title("Logs-Only RCA Performance: Baselines vs. AetherLog vs. LATS-RCA (Clean)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p2 = tmp / "methods.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths["methods"] = p2

    # 3. Noise Check (Expected False Flags vs Real Flags)
    sys_labels = ["re2ob\n(10.0 svcs/case)", "re2ss\n(10.8 svcs/case)", "re2tt\n(44.8 svcs/case)"]
    exp_false = [0.30, 0.32, 1.33]
    real_flags = [0.29, 0.71, 1.00]
    x = np.arange(len(sys_labels))
    w = 0.32
    fig, ax = plt.subplots(figsize=(7.2, 3.1), dpi=200)
    b1 = ax.bar(x - w / 2, exp_false, w, label="Expected false flags / case (placebo)", color="#94A3B8")
    b2 = ax.bar(x + w / 2, real_flags, w, label="Real flags / case (post-injection)", color=CRIMSON)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(sys_labels, fontsize=8.5)
    ax.set_ylabel("Flags per Case", fontsize=9, color=SLATE)
    ax.set_ylim(0, 1.65)
    ax.set_title("Noise vs. Signal Check (Calibrated 99th-Percentile Thresholds)", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p3 = tmp / "noise.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths["noise"] = p3

    # 4. LATS-RCA Breakdown by System and Tier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.2), dpi=200)
    s_names = ["re2ob\n(n=6)", "re2ss\n(n=6)", "re2tt\n(n=6)"]
    s_t1 = [33.3, 33.3, 0.0]
    s_t3 = [33.3, 66.7, 0.0]
    sx = np.arange(len(s_names))
    ax1.bar(sx - 0.17, s_t1, 0.34, label="Top-1 (%)", color=INDIGO)
    ax1.bar(sx + 0.17, s_t3, 0.34, label="Top-3 (%)", color=TEAL)
    for idx in range(len(s_names)):
        ax1.text(sx[idx] - 0.17, s_t1[idx] + 1.5, f"{s_t1[idx]:.0f}%", ha="center", fontsize=7.5)
        ax1.text(sx[idx] + 0.17, s_t3[idx] + 1.5, f"{s_t3[idx]:.0f}%", ha="center", fontsize=7.5)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(s_names, fontsize=8)
    ax1.set_ylim(0, 82)
    ax1.set_ylabel("Accuracy (%)", fontsize=8.5, color=SLATE)
    ax1.set_title("LATS-RCA Clean by System", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, fontsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    t_names = ["Tier B\n(n=5)", "Tier C\n(n=6)", "Tier D\n(n=5)", "Tier E\n(n=2)"]
    t_t1 = [40.0, 16.7, 20.0, 0.0]
    t_t3 = [40.0, 33.3, 40.0, 0.0]
    tx = np.arange(len(t_names))
    ax2.bar(tx - 0.17, t_t1, 0.34, label="Top-1 (%)", color=INDIGO)
    ax2.bar(tx + 0.17, t_t3, 0.34, label="Top-3 (%)", color=TEAL)
    for idx in range(len(t_names)):
        ax2.text(tx[idx] - 0.17, t_t1[idx] + 1.5, f"{t_t1[idx]:.0f}%", ha="center", fontsize=7.5)
        ax2.text(tx[idx] + 0.17, t_t3[idx] + 1.5, f"{t_t3[idx]:.0f}%", ha="center", fontsize=7.5)
    ax2.set_xticks(tx)
    ax2.set_xticklabels(t_names, fontsize=8)
    ax2.set_ylim(0, 82)
    ax2.set_title("LATS-RCA Clean by Feasibility Tier", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, fontsize=7.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    p4 = tmp / "lats_breakdown.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    paths["lats"] = p4

    return paths


def _styled_table(data: list[list[str]], col_widths: list[float], header_bg: str = NAVY) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 7.5),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(SLATE)),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LIGHT_BG)]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(BORDER)),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    tbl.setStyle(TableStyle(style))
    return tbl


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(1.8 * cm, 1.0 * cm, "RootLens Graduation Project — Consolidated Experimental Summary Report (FCIS ASU)")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    aether = json.loads(AETHER_METRICS.read_text(encoding="utf-8"))
    audit = json.loads((FEAS_DIR / "audit_report.json").read_text(encoding="utf-8"))
    unmatched = pd.read_csv(FEAS_DIR / "baseline_unmatched.csv")
    baseline_pc = pd.read_csv(FEAS_DIR / "baseline_per_case.csv")
    lats_pc = pd.read_csv(LATS_DIR / "lats_per_case.csv")

    avg_parse = sum(float(x.get("parse_rate", 0) or 0) for x in audit) / max(1, len(audit))
    total_raw_lines = sum(int(x.get("raw_lines", 0) or 0) for x in audit)

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, textColor=colors.HexColor(NAVY), leading=26, alignment=0, spaceAfter=6)
    s_sub = ParagraphStyle("SubCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=10.5, textColor=colors.HexColor(MUTED), leading=14, spaceAfter=14)
    s_h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, textColor=colors.HexColor(INDIGO), spaceBefore=14, spaceAfter=5, keepWithNext=True)
    s_h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, textColor=colors.HexColor(NAVY), spaceBefore=9, spaceAfter=3, keepWithNext=True)
    s_body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, textColor=colors.HexColor(SLATE), leading=12.5, spaceAfter=6)
    s_bullet = ParagraphStyle("BulletCustom", parent=s_body, leftIndent=12, bulletIndent=4, spaceAfter=3)
    s_caption = ParagraphStyle("CaptionCustom", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.5, textColor=colors.HexColor(MUTED), alignment=1, spaceBefore=2, spaceAfter=8)
    s_callout = ParagraphStyle("CalloutCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, textColor=colors.HexColor(NAVY), leading=12)

    with tempfile.TemporaryDirectory() as tmp_str:
        charts = _make_charts(Path(tmp_str))

        story = []
        # Cover / Header
        story.append(Paragraph("ROOTLENS GRADUATION PROJECT · EXPERIMENTAL REPORT", ParagraphStyle("Eyebrow", fontName="Helvetica-Bold", fontSize=8, textColor=colors.HexColor(INDIGO), spaceAfter=4)))
        story.append(Paragraph("RootLens Experimental Summary Report", s_title))
        story.append(Paragraph(
            "Consolidated evaluation of logs-only feasibility, statistical baselines, AetherLog (KG-RAG), "
            "and leak-free LATS-RCA (Monte Carlo Tree Search) across the RCAEval RE2 benchmark "
            "(Online Boutique, Sock Shop, Train Ticket).",
            s_sub,
        ))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor(INDIGO), spaceAfter=12))

        # KPI Cards
        kpi_data = [[
            Paragraph("<font size=7 color='#64748B'>BENCHMARK CASES</font><br/><font size=15 color='#0F172A'><b>269</b></font><br/><font size=7 color='#64748B'>243 root-in-logs · 26 unmatched</font>", styles["Normal"]),
            Paragraph("<font size=7 color='#64748B'>REALISTIC LOGS-ONLY CEILING</font><br/><font size=15 color='#4338CA'><b>14% – 38%</b></font><br/><font size=7 color='#64748B'>Top-1 across all 269 cases</font>", styles["Normal"]),
            Paragraph("<font size=7 color='#64748B'>AETHERLOG PILOT (n=15)</font><br/><font size=15 color='#DC2626'><b>6.7% Top-1</b></font><br/><font size=7 color='#64748B'>33.3% Top-3 · 10.3s/case</font>", styles["Normal"]),
            Paragraph("<font size=7 color='#64748B'>LATS-RCA CLEAN (n=18)</font><br/><font size=15 color='#0D9488'><b>22.2% Top-1</b></font><br/><font size=7 color='#64748B'>33.3% Top-3 · 37.6s · 11 calls</font>", styles["Normal"]),
        ]]
        kpi_tbl = Table(kpi_data, colWidths=[4.35 * cm] * 4)
        kpi_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LIGHT_BG)),
            ("BOX", (0, 0), (0, 0), 0.7, colors.HexColor(BORDER)),
            ("BOX", (1, 0), (1, 0), 0.7, colors.HexColor(BORDER)),
            ("BOX", (2, 0), (2, 0), 0.7, colors.HexColor(BORDER)),
            ("BOX", (3, 0), (3, 0), 0.7, colors.HexColor(BORDER)),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(kpi_tbl)
        story.append(Spacer(1, 10))

        # Executive Summary Box
        exec_tbl = Table([[Paragraph(
            "<b>Executive Verdict:</b> Across three independent experimental tracks, <b>logs alone cannot reliably localize root causes</b> "
            "in RCAEval RE2. In <b>61.0%</b> of incidents (164/269), no service exhibits a statistically significant log anomaly after fault injection; "
            "in another <b>19.7%</b> (53/269), the root service is silent while downstream/upstream services emit symptoms. "
            "Consequently, expensive LLM pipelines such as AetherLog (<b>6.7% Top-1</b>) and tree-search LATS-RCA (<b>22.2% Top-1, 11 calls/case</b>) "
            "fail to outperform simple statistical heuristics (<code>raw_nov</code>: <b>21.8%</b>) or even the 5-service root-set prior (<b>22.8%</b>). "
            "These results directly validate <b>RootLens's hybrid, evidence-gated architecture</b>: combine multi-modal telemetry (metrics + logs + traces), "
            "dependency graph propagation (PageRank), Z-score anomaly filtering, and targeted LLM synthesis instead of unguided log-only tree search.",
            s_callout,
        )]], colWidths=[17.4 * cm])
        exec_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF2FF")),
            ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(INDIGO)),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.append(exec_tbl)
        story.append(Spacer(1, 8))

        # Metadata table
        story.append(Paragraph("Report Metadata & Source Artifacts", s_h2))
        meta_rows = [
            ["Field", "Value"],
            ["Dataset", f"RCAEval RE2 — 269 cases across re2ob (90), re2ss (90), re2tt (89); {total_raw_lines:,} total raw log lines"],
            ["Audit Summary", f"Avg parse rate: {avg_parse:.2f}% | Unmatched cases (root missing from logs): {len(unmatched)} (9.7%)"],
            ["Baseline Outputs", "experiments/feasibility_and_baselines/ (feas_report.txt, baseline_per_case.csv, audit_report.json)"],
            ["AetherLog Pilot", "external/aetherlog/outputs/ (pilot_report.md, eval_metrics.json) — gemini-3.5-flash-lite + TF-IDF"],
            ["LATS-RCA Eval", "experiments/lats_rca/ (lats_report.txt, lats_per_case.csv) — gemini-3.5-flash-lite, leak-free"],
            ["Institution", "Faculty of Computer and Information Sciences, Ain Shams University (FCIS ASU) · 2026–2027"],
        ]
        story.append(_styled_table(meta_rows, [3.6 * cm, 13.8 * cm], header_bg=SLATE))

        # Section 1: Feasibility Analysis & Baselines
        story.append(PageBreak())
        story.append(Paragraph("1. Log Feasibility Audit & Statistical Baselines", s_h1))
        story.append(Paragraph(
            "Using <code>logs_feasibility.py</code>, <code>baseline_rca.py</code>, and <code>aduit.py</code>, all <b>269 RCAEval RE2 cases</b> "
            "were audited across a 3-minute post-injection window (scanning the first 6 minutes after injection) with placebo-calibrated "
            "99th-percentile flag thresholds per system (volume, error rate, template novelty). "
            f"<b>26 cases ({len(unmatched)/len(audit)*100:.1f}%)</b> had no logs emitted by the ground-truth root service "
            "(17 in <code>re2ob</code>, 0 in <code>re2ss</code>, 9 in <code>re2tt</code>), leaving <b>243 matched cases</b>.",
            s_body,
        ))
        story.append(Image(str(charts["tiers"]), width=16.8 * cm, height=7.5 * cm))
        story.append(Paragraph("Figure 1: Feasibility Tier distribution across all 269 RE2 incidents. Over 80% lack a direct root-service log flag (Tiers A+B+C).", s_caption))

        story.append(Paragraph("Feasibility Tier Counts & Percentages", s_h2))
        tier_tbl = [
            ["System", "A: No Root Logs", "B: Silent (None)", "C: Others Only", "D: Root + Others", "E: Root Alone", "Total"],
            ["re2ob", "17 (18.9%)", "59 (65.6%)", "8 (8.9%)", "6 (6.7%)", "0 (0.0%)", "90"],
            ["re2ss", "0 (0.0%)", "63 (70.0%)", "21 (23.3%)", "6 (6.7%)", "0 (0.0%)", "90"],
            ["re2tt", "9 (10.1%)", "42 (47.2%)", "24 (27.0%)", "8 (9.0%)", "6 (6.7%)", "89"],
            ["ALL", "26 (9.7%)", "164 (61.0%)", "53 (19.7%)", "20 (7.4%)", "6 (2.2%)", "269"],
        ]
        story.append(_styled_table(tier_tbl, [2.0 * cm, 2.55 * cm, 2.55 * cm, 2.6 * cm, 2.65 * cm, 2.55 * cm, 1.5 * cm]))
        story.append(Spacer(1, 6))

        story.append(Image(str(charts["noise"]), width=15.0 * cm, height=6.4 * cm))
        story.append(Paragraph("Figure 2: Placebo-calibrated false flags vs. observed post-injection flags per case. Signal-to-noise is weak, especially in re2ob and re2tt.", s_caption))

        story.append(Paragraph("Baseline & Heuristic Ranking Performance (Matched Cases, n=243)", s_h2))
        base_tbl = [
            ["Method", "Category", "Top-1 % (95% CI)", "Top-3 %", "MRR", "All-Cases Top-1 %"],
            ["random", "Chance baseline", "7.2% [7, 8]", "21.5%", "0.223", "—"],
            ["prior_rootset", "Knows 5 possible roots", "22.8% [22, 23]", "68.3%", "0.492", "20.6%"],
            ["raw_err", "Simple log heuristic", "7.4% [5, 10]", "28.2%", "0.247", "6.7%"],
            ["raw_nov", "Best simple heuristic", "21.8% [17, 27]", "38.5%", "0.365", "19.7%"],
            ["adj_combined", "Placebo-adjusted heuristic", "6.4% [3, 10]", "25.1%", "0.238", "5.8%"],
            ["flag_earliest", "Earliest flagged service", "11.3% [9, 14]", "28.2%", "0.272", "10.2%"],
            ["learned_lr_loso", "ML (unseen system LOSO)", "16.0% [12, 21]", "37.9%", "0.338", "14.5%"],
            ["learned_gb_cv", "ML (grouped CV, same sys)", "24.3% [19, 30]", "63.8%", "0.480", "21.9%"],
            ["oracle_best_of_heuristics", "Optimistic upper bound", "41.7% [36, 47]", "74.4%", "0.579", "37.7%"],
        ]
        story.append(_styled_table(base_tbl, [3.8 * cm, 3.8 * cm, 2.9 * cm, 1.9 * cm, 1.6 * cm, 2.6 * cm]))
        story.append(Spacer(1, 5))
        story.append(Paragraph(
            f"<i>Note:</i> <code>baseline_per_case.csv</code> contains {len(baseline_pc):,} per-case-method rows; "
            f"the hard ceiling (root present in logs) is <b>90.3%</b>, while the conservative detectable ceiling (root flagged) is just <b>9.7%</b>. "
            "Realistic logs-only Top-1 performance therefore lies between <b>14% and 38%</b>.",
            s_body,
        ))

        # Section 2: AetherLog Pilot
        story.append(PageBreak())
        story.append(Paragraph("2. AetherLog Feasibility Pilot (KG-RAG, n=15)", s_h1))
        kg = aether["kg_summary"]
        lt = aether["latency_and_tokens"]
        ov = aether["overall"]
        story.append(Paragraph(
            f"The AetherLog pipeline (<code>external/aetherlog/</code>) was adapted for RCAEval RE2 using "
            f"<code>{aether['model']}</code> and <code>{aether['embedding']}</code> embeddings. "
            f"Offline KG construction processed <b>{kg['train_cases']} train cases</b> into "
            f"<b>{kg['kg_nodes']} nodes</b> and <b>{kg['kg_edges']} edges</b> (entity alignment reduced 95 raw entities to 74, "
            f"<b>{kg['alignment']['reduction_pct']:.1f}% reduction</b>). Online inference was evaluated on <b>{aether['n_test_cases']} test cases</b> "
            "(5 per system).",
            s_body,
        ))
        aether_tbl = [
            ["Task", "Top-1 / Acc", "Top-3", "MRR@3", "Macro-F1"],
            ["Root-Cause Service", f"{ov['service_localization']['top1_acc']*100:.1f}%", f"{ov['service_localization']['top3_acc']*100:.1f}%", f"{ov['service_localization']['mrr_at_3']:.3f}", f"{ov['service_localization']['macro_f1']:.3f}"],
            ["Fault Type", f"{ov['fault_type_classification']['top1_acc']*100:.1f}%", f"{ov['fault_type_classification']['top3_acc']*100:.1f}%", f"{ov['fault_type_classification']['mrr_at_3']:.3f}", f"{ov['fault_type_classification']['macro_f1']:.3f}"],
            ["Joint (Service + Fault)", f"{ov['joint_service_and_fault']['accuracy']*100:.1f}%", "—", "—", f"{ov['joint_service_and_fault']['macro_f1']:.3f}"],
        ]
        story.append(_styled_table(aether_tbl, [4.6 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm]))
        story.append(Spacer(1, 6))

        story.append(Paragraph("AetherLog by System & Operational Cost", s_h2))
        asys = aether["by_system"]
        asys_tbl = [
            ["System", "N", "Service Top-1", "Service Top-3", "Fault Top-1", "Avg Latency (s)"],
            ["re2ob", str(asys["re2ob"]["n_cases"]), f"{asys['re2ob']['service']['top1_acc']*100:.1f}%", f"{asys['re2ob']['service']['top3_acc']*100:.1f}%", f"{asys['re2ob']['fault_type']['top1_acc']*100:.1f}%", f"{asys['re2ob']['avg_latency_s']:.2f}"],
            ["re2ss", str(asys["re2ss"]["n_cases"]), f"{asys['re2ss']['service']['top1_acc']*100:.1f}%", f"{asys['re2ss']['service']['top3_acc']*100:.1f}%", f"{asys['re2ss']['fault_type']['top1_acc']*100:.1f}%", f"{asys['re2ss']['avg_latency_s']:.2f}"],
            ["re2tt", str(asys["re2tt"]["n_cases"]), f"{asys['re2tt']['service']['top1_acc']*100:.1f}%", f"{asys['re2tt']['service']['top3_acc']*100:.1f}%", f"{asys['re2tt']['fault_type']['top1_acc']*100:.1f}%", f"{asys['re2tt']['avg_latency_s']:.2f}"],
        ]
        story.append(_styled_table(asys_tbl, [2.4 * cm, 1.5 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm, 3.1 * cm]))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"<b>Cost & Latency:</b> Offline KG used <b>{lt['offline_llm_usage']['calls']} calls</b> "
            f"({lt['offline_llm_usage']['total_tokens']:,} tokens, {lt['offline_llm_usage']['total_latency_s']:.1f}s). "
            f"Online inference used <b>45 calls</b> across 15 cases (<b>{lt['online_avg_tokens_per_case']:,.1f} tokens/case</b>, "
            f"<b>{lt['online_avg_case_latency_s']:.2f}s/case</b>). Notably, AetherLog collapsed onto repetitive high-frequency hub services "
            "(e.g., <code>paymentservice</code> in re2ob, <code>queue-master</code> in re2ss, <code>ts-inside-payment-service</code> in re2tt).",
            s_body,
        ))

        # Section 3: LATS-RCA Clean Evaluation
        story.append(Paragraph("3. LATS-RCA Clean (Leak-Free) Evaluation (n=18)", s_h1))
        story.append(Paragraph(
            "An initial LATS-RCA run exhibited artificial 93.3% Top-1 accuracy because raw directory names embedded the ground-truth service "
            "and fault type (e.g., <code>re2ob_checkoutservice_cpu_1</code>). All artifacts were wiped, and the runner was hardened to "
            "anonymize every incident to <code>incident_001</code>–<code>incident_018</code> across prompts, synthesis prompts, "
            "<code>_overview.txt</code>, and staged paths (mapping stored exclusively in <code>id_mapping.csv</code>). "
            "Automated post-run checks confirmed <b>0 case-ID leaks</b> and <b>0 fault-suffix leaks</b>. All <b>18/18 cases completed</b> "
            "with <code>status=ok</code> on <code>gemini-3.5-flash-lite</code> (<code>n_candidates=2</code>, <code>max_depth=3</code>, "
            "plus 1 synthesis call; retry backoff recovered 4 transient 429 rate-limit responses).",
            s_body,
        ))
        story.append(Image(str(charts["lats"]), width=17.0 * cm, height=6.3 * cm))
        story.append(Paragraph("Figure 3: Clean (leak-free) LATS-RCA accuracy by system (left) and feasibility tier (right).", s_caption))

        avg_sec = float(lats_pc["runtime_sec"].mean())
        avg_calls = float(lats_pc["llm_calls"].mean())
        avg_in = float(lats_pc["input_tokens"].mean())
        avg_out = float(lats_pc["output_tokens"].mean())

        lats_sys_tbl = [
            ["Slice", "n", "Top-1 %", "Top-3 %", "MRR", "Avg Sec", "Avg Calls"],
            ["Overall (ALL)", "18", "22.2%", "33.3%", "0.282", f"{avg_sec:.1f}", f"{avg_calls:.1f}"],
            ["System: re2ob", "6", "33.3%", "33.3%", "0.333", "41.1", "11.0"],
            ["System: re2ss", "6", "33.3%", "66.7%", "0.472", "34.8", "11.0"],
            ["System: re2tt", "6", "0.0%", "0.0%", "0.042", "37.0", "11.0"],
            ["Tier B (silent)", "5", "40.0%", "40.0%", "0.400", "16.8", "11.0"],
            ["Tier C (others flagged)", "6", "16.7%", "33.3%", "0.250", "44.4", "11.0"],
            ["Tier D (root + others)", "5", "20.0%", "40.0%", "0.267", "53.2", "11.0"],
            ["Tier E (root alone)", "2", "0.0%", "0.0%", "0.125", "30.4", "11.0"],
        ]
        story.append(_styled_table(lats_sys_tbl, [4.2 * cm, 1.3 * cm, 2.2 * cm, 2.2 * cm, 2.1 * cm, 2.3 * cm, 2.3 * cm]))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"<b>Operational Cost:</b> LATS-RCA averaged <b>{avg_calls:.1f} LLM calls/case</b>, <b>{avg_sec:.1f}s/case</b>, "
            f"and <b>{avg_in:,.0f} input / {avg_out:,.0f} output tokens/case</b> (~<b>18.1k total tokens/case</b>). "
            "On the 45-service <code>re2tt</code> system, it collapsed to <b>0.0% Top-1 / 0.0% Top-3</b>, repeatedly blaming "
            "<code>ts-admin-basic-info-service</code> (4 of 6 cases) due to context dilution and lack of topology guidance.",
            s_body,
        ))

        # Section 4: Cross-Experiment Comparison & Takeaways
        story.append(PageBreak())
        story.append(Paragraph("4. Cross-Experiment Comparison & Key Takeaways", s_h1))
        story.append(Image(str(charts["methods"]), width=17.2 * cm, height=7.6 * cm))
        story.append(Paragraph("Figure 4: Unified comparison across statistical baselines, AetherLog (n=15), and leak-free LATS-RCA (n=18) against the 14%–38% logs-only realistic Top-1 range.", s_caption))

        story.append(Paragraph("What These Experiments Proved", s_h2))
        takeaways = [
            "<b>Logs-only has a hard empirical ceiling:</b> In 61.0% of incidents (Tier B), no service flags abnormally in logs; in 19.7% (Tier C), only non-root services flag. Pure log reasoning cannot reliably cross this barrier.",
            "<b>Expensive LLM agents ≈ simple heuristics when starved of structure:</b> Leak-free LATS-RCA (22.2% Top-1, 11 calls, 37.6s/case) barely ties <code>raw_nov</code> (21.8%) and slightly trails <code>prior_rootset</code> (22.8% Top-1, 68.3% Top-3), while AetherLog scored 6.7% Top-1.",
            "<b>Scale & hub bias break naive LLM exploration:</b> On the 45-service Train Ticket (<code>re2tt</code>) benchmark, both AetherLog (0.0% Top-1/Top-3) and LATS-RCA (0.0% Top-1/Top-3) collapsed onto recurring hub services instead of isolating the fault.",
            "<b>Leakage hygiene is essential for valid RCA benchmarks:</b> Embedding case identifiers or fault labels anywhere in filenames, directories, or prompts inflates accuracy dramatically (93.3% leaked vs. 22.2% clean).",
            "<b>Direct value to RootLens:</b> Validates our decision <i>not</i> to waste 11+ LLM calls/case on unguided log-only tree search. Instead, RootLens invests its budget in deterministic multi-modal ranking first, followed by selective, evidence-grounded LLM synthesis.",
        ]
        for t in takeaways:
            story.append(Paragraph(f"• {t}", s_bullet))

        # Section 5: Current Gaps & Proposed Solutions
        story.append(Spacer(1, 6))
        story.append(Paragraph("5. Current Gaps & Proposed RootLens Roadmap", s_h1))
        story.append(Paragraph(
            "The table below maps every empirical bottleneck discovered in our feasibility, AetherLog, and LATS-RCA evaluations "
            "to the concrete architectural solution planned in RootLens.",
            s_body,
        ))
        gap_tbl = [
            ["Empirical Gap", "Evidence from Experiments", "Proposed RootLens Solution", "Expected Impact"],
            [
                Paragraph("<b>Silent roots<br/>(Tier B)</b>", s_body),
                Paragraph("61.0% (164/269) of cases show zero log anomalies anywhere after injection.", s_body),
                Paragraph("Multi-modal fusion (<b>metrics + traces + logs</b>) using robust <b>Z-score</b> anomaly detection; explicit <i>\"insufficient logs\"</i> abstention status.", s_body),
                Paragraph("Unlocks CPU/mem/delay/disk faults invisible in logs; reduces false certainty.", s_body),
            ],
            [
                Paragraph("<b>Propagation gaps<br/>(Tier C)</b>", s_body),
                Paragraph("19.7% (53/269) flag only downstream/upstream services, not the root.", s_body),
                Paragraph("<b>NetworkX</b> directed service dependency graph with <b>Personalized PageRank</b> weighted by anomaly scores.", s_body),
                Paragraph("Traces cascading symptoms back to true upstream root services.", s_body),
            ],
            [
                Paragraph("<b>Noise vs. signal</b>", s_body),
                Paragraph("re2ob: 0.29 real vs 0.30 false flags/case; re2tt: 1.00 real vs 1.33 false.", s_body),
                Paragraph("Baseline-window calibration (placebo Z-scores) + template novelty scoring instead of raw keyword/count rules.", s_body),
                Paragraph("Suppresses noisy background services before ranking.", s_body),
            ],
            [
                Paragraph("<b>Scale collapse<br/>(45 services)</b>", s_body),
                Paragraph("re2tt Top-1 = 0.0% for both AetherLog and LATS-RCA; repetitive hub bias.", s_body),
                Paragraph("<b>Candidate pruning</b> to top-K (e.g., K=5–8) graph-ranked services before any LLM invocation.", s_body),
                Paragraph("Eliminates context dilution and dramatically lowers input tokens.", s_body),
            ],
            [
                Paragraph("<b>Cost & latency of<br/>tree search</b>", s_body),
                Paragraph("LATS-RCA: 11 calls/case, 37.6s avg, ~18.1k tokens/case; hit 429 rate limits.", s_body),
                Paragraph("<b>Selective, targeted LLM calls</b> (1–2 calls max per incident) over pre-ranked Evidence Packets <code>[P1]</code>, <code>[P2]</code>.", s_body),
                Paragraph("~5×–10× faster and cheaper; avoids rate-limit bottlenecks.", s_body),
            ],
            [
                Paragraph("<b>Hallucination &<br/>leakage risk</b>", s_body),
                Paragraph("Leaked IDs inflated LATS-RCA from 22.2% to 93.3% Top-1.", s_body),
                Paragraph("Strict <code>labels</code> DB schema isolation + automated <b>Evidence Validator</b> verifying every metric/number in LLM output.", s_body),
                Paragraph("Trustworthy, auditable, leak-free evaluation & production UI.", s_body),
            ],
        ]
        gt = Table(gap_tbl, colWidths=[3.0 * cm, 4.4 * cm, 6.2 * cm, 3.8 * cm], repeatRows=1)
        gt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LIGHT_BG)]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(BORDER)),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(gt)

        story.append(Spacer(1, 14))
        story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor(BORDER), spaceAfter=6))
        story.append(Paragraph(
            "<b>Reproducibility & Repository References:</b> All source scripts and raw result tables backing this report live under "
            "<code>experiments/feasibility_and_baselines/</code>, <code>experiments/lats_rca/</code>, and <code>experiments/aetherlog/</code>. "
            "Reference upstream codebases are preserved under <code>external/aetherlog/</code> and <code>external/lats-rca/</code>.",
            ParagraphStyle("FootNote", fontName="Helvetica", fontSize=7.8, textColor=colors.HexColor(MUTED), leading=11),
        ))

        doc = SimpleDocTemplate(
            str(OUT_PDF),
            pagesize=A4,
            leftMargin=1.8 * cm,
            rightMargin=1.8 * cm,
            topMargin=1.6 * cm,
            bottomMargin=1.6 * cm,
            title="RootLens Experimental Summary Report",
            author="RootLens Team — FCIS ASU",
        )
        doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
        print(f"Generated Master PDF: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
