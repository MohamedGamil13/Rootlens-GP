"""Create a small, deterministic stratified sample from data/feas_cases.csv for LATS-RCA evaluation.

Output:
    lats_eval/lats_eval_sample.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_INPUT = REPO_ROOT / "experiments" / "feasibility_and_baselines" / "feas_cases.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "lats_eval_sample.csv"

# Target quota per (system, tier) = 18 cases total:
# - re2ob: 6 cases (no E_root_flagged_alone exists in re2ob)
# - re2ss: 6 cases (no E_root_flagged_alone exists in re2ss)
# - re2tt: 6 cases (all 4 tiers present)
DEFAULT_QUOTAS: list[tuple[str, str, int]] = [
    ("re2ob", "B_silent_nothing_flagged", 2),
    ("re2ob", "C_root_silent_others_flagged", 2),
    ("re2ob", "D_root_flagged_among_others", 2),
    ("re2ss", "B_silent_nothing_flagged", 2),
    ("re2ss", "C_root_silent_others_flagged", 2),
    ("re2ss", "D_root_flagged_among_others", 2),
    ("re2tt", "B_silent_nothing_flagged", 1),
    ("re2tt", "C_root_silent_others_flagged", 2),
    ("re2tt", "D_root_flagged_among_others", 1),
    ("re2tt", "E_root_flagged_alone", 2),
]


def _pick_diverse(group: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Pick up to k rows while maximizing distinct (fault, root) coverage."""
    shuffled = group.sample(frac=1.0, random_state=seed)
    chosen_indices: list[int] = []
    seen_faults: set[str] = set()
    seen_roots: set[str] = set()

    # Pass 1: prefer unseen fault AND unseen root
    for idx, row in shuffled.iterrows():
        if len(chosen_indices) >= k:
            break
        if row["fault"] not in seen_faults and row["root"] not in seen_roots:
            chosen_indices.append(idx)
            seen_faults.add(str(row["fault"]))
            seen_roots.add(str(row["root"]))

    # Pass 2: prefer unseen fault
    for idx, row in shuffled.iterrows():
        if len(chosen_indices) >= k:
            break
        if idx in chosen_indices:
            continue
        if row["fault"] not in seen_faults:
            chosen_indices.append(idx)
            seen_faults.add(str(row["fault"]))
            seen_roots.add(str(row["root"]))

    # Pass 3: fill remaining
    for idx, _ in shuffled.iterrows():
        if len(chosen_indices) >= k:
            break
        if idx in chosen_indices:
            continue
        chosen_indices.append(idx)

    return group.loc[chosen_indices]


def build_sample(input_csv: Path, output_csv: Path, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    if "case" not in df.columns:
        raise ValueError(f"Expected column 'case' in {input_csv}, got {list(df.columns)}")

    # Keep only cases where logs.parquet actually exists and valid_real is True
    data_dir = REPO_ROOT / "data"
    has_logs = df["case"].apply(lambda c: (data_dir / str(c) / "logs.parquet").is_file())
    pool = df[has_logs].copy()
    if "valid_real" in pool.columns:
        pool = pool[pool["valid_real"] == True].copy()  # noqa: E712

    picked_frames: list[pd.DataFrame] = []
    for i, (system, tier, quota) in enumerate(DEFAULT_QUOTAS):
        sub = pool[(pool["system"] == system) & (pool["tier"] == tier)]
        if sub.empty:
            print(f"[WARN] No matching cases for ({system}, {tier})")
            continue
        k = min(quota, len(sub))
        picked_frames.append(_pick_diverse(sub, k, seed=seed + i))

    sample = pd.concat(picked_frames, ignore_index=True)
    sample = sample.sort_values(["system", "tier", "case"]).reset_index(drop=True)

    # Expose case_id alias alongside original columns for downstream scripts
    if "case_id" not in sample.columns:
        sample.insert(0, "case_id", sample["case"])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_csv, index=False)
    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified evaluation sample for LATS-RCA.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sample = build_sample(args.input, args.output, seed=args.seed)
    print(f"Saved {len(sample)} stratified cases to {args.output}\n")
    print("Counts by system x tier:")
    print(pd.crosstab(sample["system"], sample["tier"]).to_string())
    print("\nCounts by fault:")
    print(sample["fault"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
