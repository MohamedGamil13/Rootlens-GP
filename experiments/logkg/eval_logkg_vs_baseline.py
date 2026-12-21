"""Merge LogKG results with feas_cases.csv and write experiments/logkg/logkg_report.txt."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = Path(__file__).resolve().parent
FEAS_CSV = REPO_ROOT / "experiments" / "feasibility_and_baselines" / "feas_cases.csv"
SAMPLE_CSV = EVAL_DIR / "logkg_per_case.csv"
FULL_CSV = EVAL_DIR / "logkg_full_per_case.csv"
FAULT_JSON = EVAL_DIR / "logkg_fault_summary.json"
REPORT_TXT = EVAL_DIR / "logkg_report.txt"
DOCS_REPORT_TXT = REPO_ROOT / "docs" / "reports" / "logkg_report.txt"

TIER_ORDER = [
    "B_silent_nothing_flagged",
    "C_root_silent_others_flagged",
    "D_root_flagged_among_others",
    "E_root_flagged_alone",
]


def _compute_rank(pred_rank_list: object, true_root: str) -> int | None:
    if not isinstance(pred_rank_list, str) or not pred_rank_list.strip():
        return None
    preds = [p.strip().lower() for p in pred_rank_list.split("|") if p.strip()]
    target = str(true_root).strip().lower()
    for i, svc in enumerate(preds, start=1):
        if svc == target:
            return i
    return None


def _metrics(df: pd.DataFrame) -> dict[str, float | int]:
    if df.empty:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "mrr": 0.0, "avg_sec": 0.0}
    return {
        "n": len(df),
        "top1": 100.0 * float(df["hit1"].mean()),
        "top3": 100.0 * float(df["hit3"].mean()),
        "mrr": float(df["rr"].mean()),
        "avg_sec": float(pd.to_numeric(df["runtime_sec"], errors="coerce").fillna(0).mean()),
    }


def _group_table(df: pd.DataFrame, col: str, order: list[str] | None = None) -> str:
    keys = order if order is not None else sorted(df[col].dropna().unique().tolist())
    rows = []
    for k in keys:
        sub = df[df[col] == k]
        if sub.empty:
            continue
        m = _metrics(sub)
        rows.append({col: k, "n": m["n"], "top1_%": f"{m['top1']:.1f}", "top3_%": f"{m['top3']:.1f}", "mrr": f"{m['mrr']:.3f}", "avg_sec": f"{m['avg_sec']:.2f}"})
    return pd.DataFrame(rows).to_string(index=False) if rows else "(no data)"


def _enrich(df: pd.DataFrame, feas_df: pd.DataFrame) -> pd.DataFrame:
    m = df.merge(feas_df[["case_id", "tier", "root_in_logs", "root_flag"]], on="case_id", how="left")
    m["rank"] = [_compute_rank(r.pred_rank_list, r.true_root) for r in m.itertuples(index=False)]
    m["hit1"] = m["rank"].apply(lambda x: 1 if x == 1 else 0)
    m["hit3"] = m["rank"].apply(lambda x: 1 if (x is not None and x <= 3) else 0)
    m["rr"] = m["rank"].apply(lambda x: (1.0 / x) if (x is not None and x > 0) else 0.0)
    return m


def main() -> None:
    feas_df = pd.read_csv(FEAS_CSV).rename(columns={"case": "case_id"})
    sample_df = _enrich(pd.read_csv(SAMPLE_CSV), feas_df)
    full_df = _enrich(pd.read_csv(FULL_CSV), feas_df)
    fs = json.loads(FAULT_JSON.read_text(encoding="utf-8"))

    sm = _metrics(sample_df)
    fm = _metrics(full_df)
    bar = "=" * 90
    lines = [
        "",
        bar,
        "LOGKG (LOCAL, LEAK-FREE, LOGS-ONLY) EVALUATION REPORT",
        bar,
        f"model             : LogKG (FOLR/IDF-weighted 48-d SVD template embeddings + OPTICS + RandomForest)",
        f"cv_protocol       : Per-system strict grouped CV (group = root__fault; zero repetition leakage)",
        f"llm_calls / cost  : {fs['llm_calls']} calls / $0.00 (100% local) | OPTICS folds: {fs['optics_labeled_folds']}/{fs['total_folds']}",
        f"native_fault_task : Accuracy={fs['native_fault_accuracy']*100:.1f}%  Macro-F1={fs['native_fault_macro_f1']:.3f}  (n={fm['n']})",
        "",
        f"OVERALL (n={fm['n']} full matched) : Top-1={fm['top1']:.1f}%  Top-3={fm['top3']:.1f}%  MRR={fm['mrr']:.3f}  avg_sec={fm['avg_sec']:.2f}",
        f"OVERALL (n={sm['n']} LATS sample)  : Top-1={sm['top1']:.1f}%  Top-3={sm['top3']:.1f}%  MRR={sm['mrr']:.3f}  avg_sec={sm['avg_sec']:.2f}",
        "",
        bar,
        f"1. BY SYSTEM (FULL n={fm['n']})",
        bar,
        _group_table(full_df, "system", ["re2ob", "re2ss", "re2tt"]),
        "",
        bar,
        f"2. BY FEASIBILITY TIER (FULL n={fm['n']})",
        bar,
        _group_table(full_df, "tier", TIER_ORDER),
        "",
        bar,
        f"3. BY FAULT TYPE (FULL n={fm['n']})",
        bar,
        _group_table(full_df, "fault"),
        "",
        bar,
        f"4. APPLES-TO-APPLES ON 18-CASE LATS-RCA SAMPLE (n={sm['n']})",
        bar,
        _group_table(sample_df, "system", ["re2ob", "re2ss", "re2tt"]),
        "",
        _group_table(sample_df, "tier", TIER_ORDER),
        "",
        bar,
        "5. CROSS-EXPERIMENT COMPARISON (ALL LOGS-ONLY METHODS)",
        bar,
        pd.DataFrame([
            {"method": "random", "scope": "n=243", "top1_%": "7.2", "top3_%": "21.5", "mrr": "0.223"},
            {"method": "AetherLog (KG-RAG)", "scope": "n=15", "top1_%": "6.7", "top3_%": "33.3", "mrr": "0.200"},
            {"method": "learned_lr_loso", "scope": "n=243", "top1_%": "16.0", "top3_%": "37.9", "mrr": "0.338"},
            {"method": "raw_nov (heuristic)", "scope": "n=243", "top1_%": "21.8", "top3_%": "38.5", "mrr": "0.365"},
            {"method": "LATS-RCA Clean", "scope": "n=18", "top1_%": "22.2", "top3_%": "33.3", "mrr": "0.282"},
            {"method": "prior_rootset", "scope": "n=243", "top1_%": "22.8", "top3_%": "68.3", "mrr": "0.492"},
            {"method": "LogKG (local, sample)", "scope": f"n={sm['n']}", "top1_%": f"{sm['top1']:.1f}", "top3_%": f"{sm['top3']:.1f}", "mrr": f"{sm['mrr']:.3f}"},
            {"method": "LogKG (local, full)", "scope": f"n={fm['n']}", "top1_%": f"{fm['top1']:.1f}", "top3_%": f"{fm['top3']:.1f}", "mrr": f"{fm['mrr']:.3f}"},
            {"method": "learned_gb_cv", "scope": "n=243", "top1_%": "24.3", "top3_%": "63.8", "mrr": "0.480"},
            {"method": "oracle_best_of_heuristics", "scope": "n=243", "top1_%": "41.7", "top3_%": "74.4", "mrr": "0.579"},
        ]).to_string(index=False),
        "",
    ]
    text = "\n".join(lines)
    REPORT_TXT.write_text(text, encoding="utf-8")
    DOCS_REPORT_TXT.parent.mkdir(parents=True, exist_ok=True)
    DOCS_REPORT_TXT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved report to: {REPORT_TXT}")


if __name__ == "__main__":
    main()
