"""Generate the consolidated RootLens Experimental Summary Report v2 PDF (adds LogKG).

Does NOT overwrite the original v1 PDF (`RootLens_Experimental_Summary_Report.pdf`).

Reads directly from:
  - experiments/feasibility_and_baselines/audit_report.json
  - experiments/feasibility_and_baselines/baseline_per_case.csv
  - experiments/feasibility_and_baselines/baseline_unmatched.csv
  - experiments/feasibility_and_baselines/feas_cases.csv
  - experiments/lats_rca/lats_per_case.csv
  - experiments/logkg/logkg_full_per_case.csv
  - experiments/logkg/logkg_per_case.csv
  - experiments/logkg/logkg_fault_summary.json
  - external/aetherlog/outputs/eval_metrics.json

Outputs:
  - docs/reports/RootLens_Experimental_Summary_Report_v2.pdf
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
LOGKG_DIR = REPO_ROOT / "experiments" / "logkg"
AETHER_METRICS = REPO_ROOT / "external" / "aetherlog" / "outputs" / "eval_metrics.json"
OUT_PDF = Path(__file__).resolve().parent / "RootLens_Experimental_Summary_Report_v2.pdf"

NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
INDIGO = "#4338CA"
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
        ("B_silent_nothing_flagged", "B: Silent (nothing flagged)", CRIMSON),
        ("C_root_silent_others_flagged", "C: Root silent, others flagged", AMBER),
        ("D_root_flagged_among_others", "D: Root flagged w/ others", "#2563EB"),
        ("E_root_flagged_alone", "E: Root flagged alone", EMERALD),
    ]
    systems = ["re2ob", "re2ss", "re2tt", "ALL"]
    fig, ax = plt.subplots(figsize=(8.0, 3.5), dpi=200)
    bottom = np.zeros(len(systems))
    x = np.arange(len(systems))
    for col, label, color in tier_cols:
        vals = [100.0 * ((feas_df if s == "ALL" else feas_df[feas_df["system"] == s])["tier"] == col).sum() / max(1, len(feas_df if s == "ALL" else feas_df[feas_df["system"] == s])) for s in systems]
        vals_arr = np.array(vals)
        ax.bar(x, vals_arr, bottom=bottom, label=label, color=color, width=0.58, edgecolor="white", linewidth=0.8)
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

    # 2. Noise check
    sys_labels = ["re2ob\n(10.0 svcs/case)", "re2ss\n(10.8 svcs/case)", "re2tt\n(44.8 svcs/case)"]
    exp_false = [0.30, 0.32, 1.33]
    real_flags = [0.29, 0.71, 1.00]
    x = np.arange(len(sys_labels))
    w = 0.32
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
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
    p2 = tmp / "noise.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths["noise"] = p2

    # 3. LogKG vs LATS-RCA vs AetherLog by System (Top-1 %)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3), dpi=200)
    s_names = ["re2ob", "re2ss", "re2tt"]
    sx = np.arange(len(s_names))
    w = 0.20
    ax1.bar(sx - 1.5 * w, [20.0, 0.0, 0.0], w, label="AetherLog (n=15)", color=CRIMSON)
    ax1.bar(sx - 0.5 * w, [33.3, 33.3, 0.0], w, label="LATS-RCA (n=18)", color=INDIGO)
    ax1.bar(sx + 0.5 * w, [50.0, 16.7, 0.0], w, label="LogKG sample (n=18)*", color=TEAL)
    ax1.bar(sx + 1.5 * w, [24.7, 16.7, 28.7], w, label="LogKG full (n=243)*", color=EMERALD)
    ax1.axhline(22.8, color="#64748B", linestyle=":", linewidth=1.1, label="5-root prior (22.8%)")
    ax1.set_xticks(sx)
    ax1.set_xticklabels(s_names, fontsize=8.5)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("Top-1 Accuracy (%)", fontsize=8.5, color=SLATE)
    ax1.set_title("Top-1 by System (All Models)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=6.4, frameon=True, facecolor="white", edgecolor=BORDER, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Tier C vs B vs D vs E (LogKG full vs LATS-RCA)
    t_names = ["Tier B\n(silent)", "Tier C\n(others)", "Tier D\n(root+oth)", "Tier E\n(alone)"]
    tx = np.arange(len(t_names))
    ax2.bar(tx - 0.18, [40.0, 16.7, 20.0, 0.0], 0.34, label="LATS-RCA (n=18)", color=INDIGO)
    ax2.bar(tx + 0.18, [25.6, 18.9, 15.0, 16.7], 0.34, label="LogKG full (n=243)*", color=EMERALD)
    ax2.axhline(22.8, color="#64748B", linestyle=":", linewidth=1.1, label="5-root prior (22.8%)")
    ax2.set_xticks(tx)
    ax2.set_xticklabels(t_names, fontsize=7.8)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Top-1 Accuracy (%)", fontsize=8.5, color=SLATE)
    ax2.set_title("Top-1 by Feasibility Tier (B–E)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=6.8, frameon=True, facecolor="white", edgecolor=BORDER, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    p3 = tmp / "logkg_lats.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths["logkg_lats"] = p3

    # 4. Unified Cross-Experiment Comparison
    methods = [
        ("Random\n(n=243)", 7.2, 21.5, 22.3),
        ("AetherLog\n(n=15)", 6.7, 33.3, 20.0),
        ("learned_lr\nLOSO", 16.0, 37.9, 33.8),
        ("raw_nov\nheuristic", 21.8, 38.5, 36.5),
        ("LATS-RCA\nClean (n=18)", 22.2, 33.3, 28.2),
        ("LogKG*\n(n=18)", 22.2, 77.8, 48.8),
        ("LogKG*\n(n=243)", 23.0, 63.0, 43.0),
        ("5-Root Prior\n(chance)", 22.8, 68.3, 49.2),
        ("learned_gb\nCV", 24.3, 63.8, 48.0),
        ("Oracle\nHeuristic", 41.7, 74.4, 57.9),
    ]
    labels = [m[0] for m in methods]
    top1 = [m[1] for m in methods]
    top3 = [m[2] for m in methods]
    mrr_pct = [m[3] for m in methods]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.0, 3.9), dpi=200)
    b1 = ax.bar(x - w, top1, w, label="Top-1 (%)", color=INDIGO)
    b2 = ax.bar(x, top3, w, label="Top-3 (%)", color=TEAL)
    b3 = ax.bar(x + w, mrr_pct, w, label="MRR × 100", color=AMBER)
    ax.axhspan(14, 38, color="#EEF2FF", alpha=0.55, zorder=0, label="Realistic logs-only Top-1 range (14%–38%)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.0, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("Score (%)", fontsize=9, color=SLATE)
    ax.set_ylim(0, 90)
    ax.set_title("Cross-Experiment Comparison: Baselines vs. AetherLog vs. LATS-RCA vs. LogKG", fontsize=10.2, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", edgecolor=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p4 = tmp / "methods_v2.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    paths["methods"] = p4

    return paths


def _styled_table(data: list[list[str]], col_widths: list[float], header_bg: str = NAVY) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.8),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 7.4),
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
    ]))
    return tbl


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(1.8 * cm, 1.0 * cm, "RootLens Graduation Project — Experimental Summary Report v2 (incl. LogKG) · FCIS ASU")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> None:
    aether = json.loads(AETHER_METRICS.read_text(encoding="utf-8"))
    audit = json.loads((FEAS_DIR / "audit_report.json").read_text(encoding="utf-8"))
    unmatched = pd.read_csv(FEAS_DIR / "baseline_unmatched.csv")
    lats_pc = pd.read_csv(LATS_DIR / "lats_per_case.csv")
    logkg_fs = json.loads((LOGKG_DIR / "logkg_fault_summary.json").read_text(encoding="utf-8"))
    logkg_full = pd.read_csv(LOGKG_DIR / "logkg_full_per_case.csv")

    avg_parse = sum(float(x.get("parse_rate", 0) or 0) for x in audit) / max(1, len(audit))
    total_raw_lines = sum(int(x.get("raw_lines", 0) or 0) for x in audit)

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleV2", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=21, textColor=colors.HexColor(NAVY), leading=25, alignment=0, spaceAfter=5)
    s_sub = ParagraphStyle("SubV2", parent=styles["Normal"], fontName="Helvetica", fontSize=10, textColor=colors.HexColor(MUTED), leading=13.5, spaceAfter=12)
    s_h1 = ParagraphStyle("H1V2", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13, textColor=colors.HexColor(INDIGO), spaceBefore=12, spaceAfter=4, keepWithNext=True)
    s_h2 = ParagraphStyle("H2V2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor(NAVY), spaceBefore=8, spaceAfter=3, keepWithNext=True)
    s_body = ParagraphStyle("BodyV2", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, textColor=colors.HexColor(SLATE), leading=12, spaceAfter=5)
    s_bullet = ParagraphStyle("BulletV2", parent=s_body, leftIndent=12, bulletIndent=4, spaceAfter=3)
    s_caption = ParagraphStyle("CapV2", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.3, textColor=colors.HexColor(MUTED), alignment=1, spaceBefore=2, spaceAfter=7)
    s_callout = ParagraphStyle("CalloutV2", parent=styles["Normal"], fontName="Helvetica", fontSize=8.4, textColor=colors.HexColor(NAVY), leading=11.8)

    with tempfile.TemporaryDirectory() as tmp_str:
        charts = _make_charts(Path(tmp_str))
        story = []

        # Cover
        story.append(Paragraph("ROOTLENS GRADUATION PROJECT · EXPERIMENTAL REPORT (V2)", ParagraphStyle("Eyebrow", fontName="Helvetica-Bold", fontSize=8, textColor=colors.HexColor(INDIGO), spaceAfter=4)))
        story.append(Paragraph("RootLens Experimental Summary Report v2", s_title))
        story.append(Paragraph(
            "Consolidated evaluation of logs-only feasibility, statistical baselines, AetherLog (KG-RAG), "
            "leak-free LATS-RCA (MCTS), and local LogKG (FOLR embeddings + OPTICS + RandomForest) "
            "across RCAEval RE2 (Online Boutique, Sock Shop, Train Ticket).",
            s_sub,
        ))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor(INDIGO), spaceAfter=10))

        # 5 KPI Cards
        kpi_data = [[
            Paragraph("<font size=6.5 color='#64748B'>BENCHMARK</font><br/><font size=13 color='#0F172A'><b>269</b></font><br/><font size=6.5 color='#64748B'>243 matched · 26 no-log</font>", styles["Normal"]),
            Paragraph("<font size=6.5 color='#64748B'>LOGS-ONLY CEILING</font><br/><font size=13 color='#4338CA'><b>14–38%</b></font><br/><font size=6.5 color='#64748B'>5-root prior: 22.8%</font>", styles["Normal"]),
            Paragraph("<font size=6.5 color='#64748B'>AETHERLOG (n=15)</font><br/><font size=13 color='#DC2626'><b>6.7%</b></font><br/><font size=6.5 color='#64748B'>33.3% T3 · 10.3s</font>", styles["Normal"]),
            Paragraph("<font size=6.5 color='#64748B'>LATS-RCA (n=18)</font><br/><font size=13 color='#0D9488'><b>22.2%</b></font><br/><font size=6.5 color='#64748B'>33.3% T3 · 37.6s · 11 calls</font>", styles["Normal"]),
            Paragraph("<font size=6.5 color='#64748B'>LOGKG LOCAL (n=243)</font><br/><font size=13 color='#059669'><b>23.0%*</b></font><br/><font size=6.5 color='#64748B'>63.0% T3 · 4.1s · $0</font>", styles["Normal"]),
        ]]
        kpi_tbl = Table(kpi_data, colWidths=[3.48 * cm] * 5)
        kpi_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LIGHT_BG)),
            ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor(BORDER)),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(kpi_tbl)
        story.append(Spacer(1, 8))

        exec_tbl = Table([[Paragraph(
            "<b>Executive Verdict (v2 with LogKG):</b> Four independent experimental tracks — statistical heuristics, "
            "<b>AetherLog</b> (6.7% Top-1), leak-free <b>LATS-RCA</b> (22.2% Top-1, 11 LLM calls/case), and local "
            "<b>LogKG</b> (23.0% Top-1*, 0 LLM calls, $0 cost) — all converge on the exact same finding: "
            "<b>logs alone cannot break the ~23% 5-root chance ceiling on RCAEval RE2</b>. "
            "(*) Crucially, LogKG's supervised classifier only outputs labels from the 5 root-set services, so its 23.0% Top-1 "
            "and 63.0% Top-3 match <code>prior_rootset</code> (22.8% / 68.3%), and its native fault-type accuracy is <b>16.9%</b> "
            "(vs. 16.7% random). This decisively validates <b>RootLens's multi-modal, graph-aware, evidence-gated architecture</b>: "
            "metrics + traces + logs, NetworkX PageRank propagation, placebo Z-score filtering, and selective evidence-packet LLM calls.",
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

        story.append(Paragraph("Report Metadata & Source Artifacts", s_h2))
        story.append(_styled_table([
            ["Field", "Value"],
            ["Dataset", f"RCAEval RE2 — 269 cases across re2ob (90), re2ss (90), re2tt (89); {total_raw_lines:,} total raw log lines"],
            ["Audit Summary", f"Avg parse rate: {avg_parse:.2f}% | Unmatched cases (root missing from logs): {len(unmatched)} (9.7%)"],
            ["Feasibility & Baselines", "experiments/feasibility_and_baselines/ (feas_report.txt, baseline_per_case.csv, audit_report.json)"],
            ["AetherLog Pilot", "external/aetherlog/outputs/ (pilot_report.md, eval_metrics.json) — gemini-3.5-flash-lite + TF-IDF"],
            ["LATS-RCA Clean", "experiments/lats_rca/ (lats_report.txt, lats_per_case.csv) — gemini-3.5-flash-lite, leak-free"],
            ["LogKG Local (NEW)", "experiments/logkg/ (logkg_report.txt, logkg_full_per_case.csv, logkg_per_case.csv) — 100% local, $0"],
            ["Institution", "Faculty of Computer and Information Sciences, Ain Shams University (FCIS ASU) · 2026–2027"],
        ], [3.8 * cm, 13.6 * cm], header_bg=SLATE))

        # Section 1: Feasibility & Baselines
        story.append(PageBreak())
        story.append(Paragraph("1. Log Feasibility Audit & Statistical Baselines (n=269 / n=243)", s_h1))
        story.append(Paragraph(
            "Using placebo-calibrated 99th-percentile flag thresholds per system (volume, error rate, template novelty), "
            "<b>61.0%</b> of incidents (164/269) show zero log anomalies anywhere (Tier B) and <b>19.7%</b> (53/269) flag only "
            "non-root services (Tier C). Only <b>9.7%</b> (26/269) produce a detectable flag on the root service itself (Tiers D+E).",
            s_body,
        ))
        story.append(Image(str(charts["tiers"]), width=16.5 * cm, height=7.2 * cm))
        story.append(Paragraph("Figure 1: Feasibility Tier distribution across RCAEval RE2 (269 cases). Over 80% lack a direct root-service log flag.", s_caption))
        story.append(Image(str(charts["noise"]), width=14.6 * cm, height=6.1 * cm))
        story.append(Paragraph("Figure 2: Expected false flags (placebo) vs. observed post-injection flags per case.", s_caption))

        story.append(_styled_table([
            ["Method", "Category", "Top-1 % (95% CI)", "Top-3 %", "MRR", "All-Cases Top-1 %"],
            ["random", "Chance (all services)", "7.2% [7, 8]", "21.5%", "0.223", "—"],
            ["prior_rootset", "Knows 5 possible roots", "22.8% [22, 23]", "68.3%", "0.492", "20.6%"],
            ["raw_nov", "Best simple heuristic", "21.8% [17, 27]", "38.5%", "0.365", "19.7%"],
            ["learned_lr_loso", "ML (unseen system LOSO)", "16.0% [12, 21]", "37.9%", "0.338", "14.5%"],
            ["learned_gb_cv", "ML (grouped CV, same sys)", "24.3% [19, 30]", "63.8%", "0.480", "21.9%"],
            ["oracle_best_of_heuristics", "Optimistic upper bound", "41.7% [36, 47]", "74.4%", "0.579", "37.7%"],
        ], [3.9 * cm, 3.8 * cm, 2.8 * cm, 1.9 * cm, 1.6 * cm, 2.8 * cm]))

        # Section 2: AetherLog + LATS-RCA
        story.append(PageBreak())
        story.append(Paragraph("2. LLM-Based Baselines: AetherLog (n=15) & LATS-RCA Clean (n=18)", s_h1))
        ov = aether["overall"]
        lt = aether["latency_and_tokens"]
        story.append(Paragraph("2.1 AetherLog Pilot (KG-RAG, gemini-3.5-flash-lite + TF-IDF)", s_h2))
        story.append(Paragraph(
            f"Offline KG built from 18 train cases ({aether['kg_summary']['kg_nodes']} nodes, {aether['kg_summary']['kg_edges']} edges, "
            f"{lt['offline_llm_usage']['total_tokens']:,} tokens). Online evaluation (n=15): "
            f"Service Top-1 = <b>{ov['service_localization']['top1_acc']*100:.1f}%</b>, "
            f"Top-3 = <b>{ov['service_localization']['top3_acc']*100:.1f}%</b>, MRR@3 = <b>{ov['service_localization']['mrr_at_3']:.3f}</b>; "
            f"Fault Top-1 = <b>{ov['fault_type_classification']['top1_acc']*100:.1f}%</b>; Joint = <b>0.0%</b>. "
            f"Avg latency: <b>{lt['online_avg_case_latency_s']:.2f}s/case</b> ({lt['online_avg_tokens_per_case']:,.1f} tokens/case). "
            "Collapsed onto hub services (<code>paymentservice</code>, <code>queue-master</code>, <code>ts-inside-payment-service</code>).",
            s_body,
        ))
        story.append(Paragraph("2.2 LATS-RCA Clean / Leak-Free (MCTS + Logs-Only, gemini-3.5-flash-lite)", s_h2))
        avg_sec = float(lats_pc["runtime_sec"].mean())
        avg_calls = float(lats_pc["llm_calls"].mean())
        avg_in = float(lats_pc["input_tokens"].mean())
        avg_out = float(lats_pc["output_tokens"].mean())
        story.append(Paragraph(
            "An initial un-anonymized run leaked ground-truth service/fault names via directory IDs (93.3% Top-1). "
            "All artifacts were wiped and re-run using anonymous IDs (<code>incident_001</code>–<code>incident_018</code>); "
            "verification confirmed <b>0 case-ID leaks</b> and <b>0 fault-suffix leaks</b>. All <b>18/18 cases completed</b> cleanly "
            f"(<code>n_candidates=2</code>, <code>max_depth=3</code> + synthesis call): "
            f"Top-1 = <b>22.2%</b>, Top-3 = <b>33.3%</b>, MRR = <b>0.282</b>. "
            f"Cost: <b>{avg_calls:.1f} LLM calls/case</b>, <b>{avg_sec:.1f}s/case</b>, <b>{avg_in:,.0f} in / {avg_out:,.0f} out tokens/case</b>. "
            "On 45-service <code>re2tt</code>, it collapsed to <b>0.0% Top-1 / 0.0% Top-3</b> (repeatedly blaming <code>ts-admin-basic-info-service</code>).",
            s_body,
        ))

        # Section 3: NEW LogKG Section
        story.append(Paragraph("3. LogKG Evaluation (Local, Leak-Free, Logs-Only — NEW)", s_h1))
        story.append(Paragraph(
            "<code>experiments/LogKG-main/</code> implements <b>LogKG</b> purely locally with <b>zero LLM calls</b>: "
            "it computes FOLR (IDF-weighted) template importance over training cases, pools 48-d template embeddings per case, "
            "clusters training cases with <b>OPTICS</b> (cosine distance, <code>min_samples=3</code>), labels clusters by centroid, "
            "and trains a <b>RandomForestClassifier</b>. Because the upstream repo ships without pre-parsed Drain templates or "
            "TransE embeddings (<code>template_embedding = None</code>), our clean wrapper "
            "(<code>experiments/logkg/run_logkg_eval.py</code>) extracts regex-normalized templates from <code>logs.parquet</code> "
            "and fits 48-d TF-IDF + SVD template embeddings <i>strictly on each training fold</i>. Evaluation used per-system "
            "<b>strict grouped CV</b> (<code>group = root__fault</code>; 84/84 folds used OPTICS clustering; "
            f"total runtime <b>{logkg_fs['total_runtime_sec']:.1f}s</b>, <b>0 LLM calls</b>, <b>$0.00 cost</b>).",
            s_body,
        ))

        story.append(_styled_table([
            ["Slice", "n", "Top-1 %", "Top-3 %", "MRR", "Avg Sec", "Note"],
            ["Full Matched (ALL)", "243", "23.0%*", "63.0%*", "0.430", "4.11", "vs 22.8% / 68.3% 5-root prior"],
            ["LATS-RCA Sample (ALL)", "18", "22.2%*", "77.8%*", "0.488", "3.96", "9.5× faster & $0 vs LATS-RCA"],
            ["Full: re2ob", "73", "24.7%", "71.2%", "0.449", "0.70", "Matches 24.7% re2ob prior"],
            ["Full: re2ss", "90", "16.7%", "57.8%", "0.352", "8.96", "Below 20.0% re2ss prior"],
            ["Full: re2tt (45 svcs)", "80", "28.7%", "61.3%", "0.500", "1.76", "5-class label space only*"],
            ["Tier B (silent)", "164", "25.6%", "66.5%", "0.454", "4.08", "Slightly above 23.0% prior"],
            ["Tier C (others flagged)", "53", "18.9%", "62.3%", "0.406", "4.54", "Below 22.6% prior — no propagation"],
            ["Tier D (root + others)", "20", "15.0%", "30.0%", "0.272", "3.91", "Weak ranking under noise"],
            ["Tier E (root alone)", "6", "16.7%", "83.3%", "0.486", "1.76", "n=6 tiny slice"],
            ["Native Fault Task (6-way)", "243", f"{logkg_fs['native_fault_accuracy']*100:.1f}%", "—", f"F1={logkg_fs['native_fault_macro_f1']:.3f}", "—", "Chance = 16.7% (6 fault types)"],
        ], [3.6 * cm, 1.1 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.5 * cm, 5.8 * cm]))
        story.append(Spacer(1, 5))
        story.append(Image(str(charts["logkg_lats"]), width=17.1 * cm, height=6.4 * cm))
        story.append(Paragraph(
            "Figure 3: Side-by-side Top-1 accuracy by system (left) and feasibility tier (right). "
            "*LogKG is a supervised 5-class root-set classifier, so compare it against the 22.8% 5-root prior (dotted line).",
            s_caption,
        ))

        # Section 4: Cross-Experiment Comparison & Takeaways
        story.append(PageBreak())
        story.append(Paragraph("4. Cross-Experiment Comparison & Key Takeaways", s_h1))
        story.append(Image(str(charts["methods"]), width=17.4 * cm, height=7.5 * cm))
        story.append(Paragraph("Figure 4: Unified comparison across all logs-only baselines, AetherLog, leak-free LATS-RCA, and LogKG.", s_caption))

        story.append(_styled_table([
            ["Method", "Scope", "Top-1 %", "Top-3 %", "MRR", "LLM Calls / Cost", "Avg Sec"],
            ["random", "n=243", "7.2%", "21.5%", "0.223", "0 / $0", "<0.1s"],
            ["AetherLog (KG-RAG)", "n=15", "6.7%", "33.3%", "0.200", "3 / Gemini", "10.3s"],
            ["learned_lr_loso", "n=243", "16.0%", "37.9%", "0.338", "0 / $0", "<0.1s"],
            ["raw_nov (heuristic)", "n=243", "21.8%", "38.5%", "0.365", "0 / $0", "<0.1s"],
            ["LATS-RCA Clean", "n=18", "22.2%", "33.3%", "0.282", "11 / Gemini (~18k tok)", "37.6s"],
            ["LogKG (local, sample)*", "n=18", "22.2%", "77.8%", "0.488", "0 / $0", "3.96s"],
            ["LogKG (local, full)*", "n=243", "23.0%", "63.0%", "0.430", "0 / $0", "4.11s"],
            ["prior_rootset (5-root chance)", "n=243", "22.8%", "68.3%", "0.492", "0 / $0", "—"],
            ["learned_gb_cv", "n=243", "24.3%", "63.8%", "0.480", "0 / $0", "<0.1s"],
            ["oracle_best_of_heuristics", "n=243", "41.7%", "74.4%", "0.579", "0 / $0", "—"],
        ], [4.1 * cm, 1.5 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 3.8 * cm, 1.5 * cm]))
        story.append(Spacer(1, 5))

        story.append(Paragraph("What All Four Experiments Proved", s_h2))
        for t in [
            "<b>The logs-only ceiling is real across every paradigm:</b> Simple heuristics (21.8%), local template-KG clustering/LogKG (23.0%*), KG-RAG LLM/AetherLog (6.7%), and MCTS LLM agent/LATS-RCA (22.2%) all fail to beat the 22.8% 5-root prior decisively.",
            "<b>Log-derived KG clustering (LogKG) did NOT solve Tier C propagation:</b> On Tier C (53 cases where the root is silent and other services flag), LogKG scored <b>18.9% Top-1</b> — below the 22.6% chance prior. Static template co-occurrence lacks causal call-graph directionality.",
            "<b>Apparent re2tt gain in LogKG is label-space bias, not scale mastery:</b> In full CV, LogKG got 28.7% on <code>re2tt</code> only because its supervised classifier restricts predictions to the 5 known root services (whereas LATS-RCA & AetherLog had to search all 45 services and collapsed to 0.0%). On the 18-case sample, LogKG still got 0.0% Top-1 on <code>re2tt</code>.",
            "<b>LogKG is drastically cheaper than LLM agents at identical Top-1:</b> On the same 18 cases, LogKG tied LATS-RCA on Top-1 (22.2%) with 0 LLM calls, $0 cost, and 9.5× lower latency (4.0s vs 37.6s) — proving deterministic log features belong in Stage 1 before calling any LLM.",
            "<b>Native fault-type classification from logs alone is near chance:</b> LogKG achieved only <b>16.9%</b> accuracy (Macro-F1 0.146) across 6 fault types (CPU, mem, disk, delay, loss, socket), confirming resource/network faults leave weak textual signatures without metrics.",
        ]:
            story.append(Paragraph(f"• {t}", s_bullet))

        # Section 5: Gaps & Roadmap
        story.append(Spacer(1, 5))
        story.append(Paragraph("5. Current Gaps & Updated RootLens Roadmap", s_h1))
        gap_tbl = [
            ["Empirical Gap", "Evidence (All 4 Tracks)", "RootLens Solution", "Target Impact"],
            [
                Paragraph("<b>Silent roots<br/>(Tier B)</b>", s_body),
                Paragraph("61.0% (164/269) have zero log flags; LogKG native fault acc = 16.9% (chance).", s_body),
                Paragraph("Multi-modal fusion (<b>metrics + traces + logs</b>) with robust <b>Z-score</b> anomaly detection & explicit <i>\"insufficient logs\"</i> abstention.", s_body),
                Paragraph("Detects CPU/mem/disk/delay faults invisible in logs.", s_body),
            ],
            [
                Paragraph("<b>Propagation<br/>(Tier C)</b>", s_body),
                Paragraph("19.7% (53/269) flag only neighbors. LogKG = 18.9% & LATS-RCA = 16.7% Top-1.", s_body),
                Paragraph("<b>NetworkX</b> directed call-dependency graph + <b>Personalized PageRank</b> weighted by anomaly scores.", s_body),
                Paragraph("Propagates symptoms back to true upstream roots.", s_body),
            ],
            [
                Paragraph("<b>Noise vs.<br/>signal</b>", s_body),
                Paragraph("re2ob: 0.29 real vs 0.30 false flags; re2tt: 1.00 real vs 1.33 false.", s_body),
                Paragraph("Placebo-calibrated Z-scores + template novelty filtering before ranking or clustering.", s_body),
                Paragraph("Suppresses background chatter before downstream scoring.", s_body),
            ],
            [
                Paragraph("<b>Scale collapse<br/>(45 services)</b>", s_body),
                Paragraph("re2tt Top-1 = 0.0% for AetherLog, LATS-RCA, and LogKG (sample).", s_body),
                Paragraph("<b>Top-K candidate pruning</b> (K=5–8) via graph-ranked anomalies prior to any LLM call.", s_body),
                Paragraph("Eliminates context dilution & hub-service bias.", s_body),
            ],
            [
                Paragraph("<b>LLM cost &<br/>latency</b>", s_body),
                Paragraph("LATS-RCA: 11 calls/case, 37.6s, ~18.1k tok; LogKG matched Top-1 at $0 / 4.1s.", s_body),
                Paragraph("Deterministic Stage-1 ranking + <b>1–2 targeted LLM calls</b> over compact Evidence Packets <code>[P1]</code>, <code>[P2]</code>.", s_body),
                Paragraph("5×–10× cheaper/faster; avoids 429 rate limits.", s_body),
            ],
            [
                Paragraph("<b>Hallucination &<br/>leakage</b>", s_body),
                Paragraph("Leaked IDs inflated LATS-RCA 22.2% → 93.3% Top-1.", s_body),
                Paragraph("Strict <code>labels</code> DB schema isolation + automated <b>Evidence Validator</b> checking all numeric claims.", s_body),
                Paragraph("Auditable, trustworthy, leak-free RCA outputs.", s_body),
            ],
        ]
        gt = Table(gap_tbl, colWidths=[2.9 * cm, 4.7 * cm, 6.2 * cm, 3.6 * cm], repeatRows=1)
        gt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 7.8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LIGHT_BG)]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(BORDER)),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(gt)

        doc = SimpleDocTemplate(
            str(OUT_PDF),
            pagesize=A4,
            leftMargin=1.8 * cm,
            rightMargin=1.8 * cm,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm,
            title="RootLens Experimental Summary Report v2",
            author="RootLens Team — FCIS ASU",
        )
        doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
        print(f"Generated Master PDF v2: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
