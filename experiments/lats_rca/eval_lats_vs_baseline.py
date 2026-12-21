"""Merge lats_per_case.csv with data/feas_cases.csv and write lats_report.txt.

Outputs:
    lats_eval/lats_eval_merged.csv
    lats_eval/lats_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_LATS_CSV = EVAL_DIR / "lats_per_case.csv"
DEFAULT_FEAS_CSV = REPO_ROOT / "experiments" / "feasibility_and_baselines" / "feas_cases.csv"
DEFAULT_MERGED_CSV = EVAL_DIR / "lats_eval_merged.csv"
DEFAULT_REPORT_TXT = EVAL_DIR / "lats_report.txt"

TIER_ORDER = [
    "A_root_has_no_logs",
    "B_silent_nothing_flagged",
    "C_root_silent_others_flagged",
    "D_root_flagged_among_others",
    "E_root_flagged_alone",
]

# Reference numbers from data/feas_report.txt (Section 3, ALL SYSTEMS, n=243 matched cases)
BASELINE_REF = {
    "random": (7.2, 21.5, 0.223),
    "prior_rootset": (22.8, 68.3, 0.492),
    "raw_nov": (21.8, 38.5, 0.365),
    "learned_lr_loso": (16.0, 37.9, 0.338),
    "learned_gb_cv": (24.3, 63.8, 0.480),
    "oracle_best_of_heuristics": (41.7, 74.4, 0.579),
}


def _compute_rank(pred_rank_list: object, true_root: str) -> int | None:
    if not isinstance(pred_rank_list, str) or not pred_rank_list.strip():
        return None
    preds = [p.strip().lower() for p in pred_rank_list.split("|") if p.strip()]
    target = str(true_root).strip().lower()
    for idx, svc in enumerate(preds, start=1):
        if svc == target:
            return idx
    return None


def _summarize(df: pd.DataFrame) -> dict[str, float | int]:
    n = len(df)
    if n == 0:
        return {
            "n": 0,
            "ok": 0,
            "top1": 0.0,
            "top3": 0.0,
            "mrr": 0.0,
            "avg_runtime_sec": 0.0,
            "avg_llm_calls": 0.0,
            "avg_in_tok": 0.0,
            "avg_out_tok": 0.0,
        }
    return {
        "n": n,
        "ok": int((df["status"] == "ok").sum()),
        "top1": 100.0 * float(df["hit_top1"].mean()),
        "top3": 100.0 * float(df["hit_top3"].mean()),
        "mrr": float(df["rr"].mean()),
        "avg_runtime_sec": float(pd.to_numeric(df["runtime_sec"], errors="coerce").fillna(0).mean()),
        "avg_llm_calls": float(pd.to_numeric(df["llm_calls"], errors="coerce").fillna(0).mean()),
        "avg_in_tok": float(pd.to_numeric(df["input_tokens"], errors="coerce").fillna(0).mean()),
        "avg_out_tok": float(pd.to_numeric(df["output_tokens"], errors="coerce").fillna(0).mean()),
    }


def _group_table(df: pd.DataFrame, group_col: str, order: list[str] | None = None) -> str:
    rows = []
    keys = order if order is not None else sorted(df[group_col].dropna().unique().tolist())
    for key in keys:
        sub = df[df[group_col] == key]
        if sub.empty:
            continue
        s = _summarize(sub)
        rows.append(
            {
                group_col: key,
                "n": s["n"],
                "ok": s["ok"],
                "top1_%": f"{s['top1']:.1f}",
                "top3_%": f"{s['top3']:.1f}",
                "mrr": f"{s['mrr']:.3f}",
                "avg_sec": f"{s['avg_runtime_sec']:.1f}",
                "avg_calls": f"{s['avg_llm_calls']:.1f}",
            }
        )
    if not rows:
        return "(no data)"
    return pd.DataFrame(rows).to_string(index=False)


def evaluate(lats_csv: Path, feas_csv: Path, merged_csv: Path, report_txt: Path) -> None:
    lats_df = pd.read_csv(lats_csv)
    feas_df = pd.read_csv(feas_csv)
    if "case_id" not in feas_df.columns and "case" in feas_df.columns:
        feas_df = feas_df.rename(columns={"case": "case_id"})

    # Keep latest record per case_id if resumed multiple times
    lats_df = lats_df.drop_duplicates(subset=["case_id"], keep="last")

    merged = lats_df.merge(
        feas_df[["case_id", "tier", "root_in_logs", "root_flag", "n_flag", "n_other", "n_services"]],
        on="case_id",
        how="left",
    )

    merged["rank"] = [
        _compute_rank(r.pred_rank_list, r.true_root) for r in merged.itertuples(index=False)
    ]
    merged["hit_top1"] = merged["rank"].apply(lambda x: 1 if x == 1 else 0)
    merged["hit_top3"] = merged["rank"].apply(lambda x: 1 if (x is not None and x <= 3) else 0)
    merged["rr"] = merged["rank"].apply(lambda x: (1.0 / x) if (x is not None and x > 0) else 0.0)

    merged_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(merged_csv, index=False)

    overall = _summarize(merged)
    ok_only = _summarize(merged[merged["status"] == "ok"])

    lines: list[str] = []
    bar = "=" * 90
    lines.append("")
    lines.append(bar)
    lines.append("LATS-RCA (LOGS-ONLY) vs BASELINE FEASIBILITY REPORT")
    lines.append(bar)
    lines.append(f"evaluated_cases = {overall['n']}  (status=ok: {overall['ok']}, errors: {overall['n'] - overall['ok']})")
    lines.append(
        f"overall (all)   : Top-1={overall['top1']:.1f}%  Top-3={overall['top3']:.1f}%  "
        f"MRR={overall['mrr']:.3f}  avg_sec={overall['avg_runtime_sec']:.1f}  "
        f"avg_calls={overall['avg_llm_calls']:.1f}  "
        f"avg_tokens(in/out)={overall['avg_in_tok']:.0f}/{overall['avg_out_tok']:.0f}"
    )
    lines.append(
        f"overall (ok)    : Top-1={ok_only['top1']:.1f}%  Top-3={ok_only['top3']:.1f}%  "
        f"MRR={ok_only['mrr']:.3f}  avg_sec={ok_only['avg_runtime_sec']:.1f}  "
        f"avg_calls={ok_only['avg_llm_calls']:.1f}"
    )

    lines.append("")
    lines.append(bar)
    lines.append("1. BY SYSTEM")
    lines.append(bar)
    lines.append(_group_table(merged, "system", order=["re2ob", "re2ss", "re2tt"]))

    lines.append("")
    lines.append(bar)
    lines.append("2. BY FEASIBILITY TIER (A-E)")
    lines.append(bar)
    lines.append(_group_table(merged, "tier", order=TIER_ORDER))

    lines.append("")
    lines.append(bar)
    lines.append("3. BY FAULT TYPE")
    lines.append(bar)
    lines.append(_group_table(merged, "fault"))

    lines.append("")
    lines.append(bar)
    lines.append("4. COMPARISON VS FULL BASELINE (data/feas_report.txt, n=243 matched cases)")
    lines.append(bar)
    comp_rows = [
        {
            "method": "LATS-RCA (sample, logs-only)",
            "scope": f"n={overall['n']}",
            "top1_%": f"{overall['top1']:.1f}",
            "top3_%": f"{overall['top3']:.1f}",
            "mrr": f"{overall['mrr']:.3f}",
        }
    ]
    for name, (t1, t3, mrr) in BASELINE_REF.items():
        comp_rows.append(
            {
                "method": name,
                "scope": "feas_report (n=243)",
                "top1_%": f"{t1:.1f}",
                "top3_%": f"{t3:.1f}",
                "mrr": f"{mrr:.3f}",
            }
        )
    lines.append(pd.DataFrame(comp_rows).to_string(index=False))
    lines.append("")

    report_text = "\n".join(lines)
    report_txt.parent.mkdir(parents=True, exist_ok=True)
    report_txt.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"Saved merged CSV to: {merged_csv}")
    print(f"Saved report to    : {report_txt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LATS-RCA results vs feas_report baseline.")
    parser.add_argument("--lats", type=Path, default=DEFAULT_LATS_CSV)
    parser.add_argument("--feas", type=Path, default=DEFAULT_FEAS_CSV)
    parser.add_argument("--merged", type=Path, default=DEFAULT_MERGED_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_TXT)
    args = parser.parse_args()

    evaluate(args.lats, args.feas, args.merged, args.report)


if __name__ == "__main__":
    main()
