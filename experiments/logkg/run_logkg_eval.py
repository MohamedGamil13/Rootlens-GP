"""Leak-free, 100% local LogKG evaluation runner on RCAEval RE2 (logs-only).

Adapts the upstream `experiments/LogKG-main/code/model.py` pipeline without
modifying `LogKG-main/`:
  1. Parses `data/<case>/logs.parquet` ([inject_time, inject_time + 360s]) into
     normalized templates with MD5 `EventId`s (replacing Drain pre-parsing).
  2. Fits local 48-d template embeddings strictly on each training fold using
     TF-IDF + TruncatedSVD over `(service, template)` tokens (zero API cost,
     zero test leakage; upstream notebook has `template_embedding = None`).
  3. Runs LogKG's exact FOLR (IDF-weighted) template embedding pooling.
  4. Clusters training case embeddings with OPTICS (cosine), assigns cluster
     labels from centroids, and fits RandomForestClassifier to produce a
     ranked probability list over candidate services.
     (Falls back cleanly to direct RandomForestClassifier on the LogKG FOLR
     embeddings if OPTICS finds <2 clusters on a given fold.)
  5. Evaluates using strict grouped CV (`group = (system, root, fault)`) so
     repetitions of the same fault never straddle train/test.

Outputs:
  - experiments/logkg/logkg_per_case.csv       (18-case sample matching LATS-RCA)
  - experiments/logkg/logkg_full_per_case.csv  (all matched cases, n=243)
  - experiments/logkg/logkg_id_mapping.csv     (anonymous ID mapping)
  - experiments/logkg/logkg_fault_summary.json (bonus: native fault-type accuracy)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy import linalg as la
from sklearn.cluster import OPTICS
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
FEAS_CSV = REPO_ROOT / "experiments" / "feasibility_and_baselines" / "feas_cases.csv"
SAMPLE_CSV = REPO_ROOT / "experiments" / "lats_rca" / "lats_eval_sample.csv"

OUT_SAMPLE_CSV = EVAL_DIR / "logkg_per_case.csv"
OUT_FULL_CSV = EVAL_DIR / "logkg_full_per_case.csv"
OUT_ID_MAP = EVAL_DIR / "logkg_id_mapping.csv"
OUT_FAULT_JSON = EVAL_DIR / "logkg_fault_summary.json"

OUTPUT_COLUMNS = [
    "case_id",
    "system",
    "fault",
    "true_root",
    "pred_rank_list",
    "top1_pred",
    "runtime_sec",
    "status",
    "error",
]

# Simple deterministic regexes to normalize raw log lines into Drain-style templates
_RE_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_RE_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_RE_HEX = re.compile(r"\b0x[0-9a-f]+\b|\b[0-9a-f]{16,}\b", re.I)
_RE_NUM = re.compile(r"\b\d+(?:\.\d+)?\b")
_RE_WS = re.compile(r"\s+")


def normalize_template(msg: str) -> str:
    t = _RE_UUID.sub("<UUID>", msg)
    t = _RE_IP.sub("<IP>", t)
    t = _RE_HEX.sub("<HEX>", t)
    t = _RE_NUM.sub("<NUM>", t)
    return _RE_WS.sub(" ", t).strip()[:200]


def template_to_event_id(service: str, tmpl: str) -> str:
    key = f"{service}|{tmpl}"
    return hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()[:10]


def load_case_template_counts(
    case_id: str,
    post_sec: int = 360,
    max_rows: int = 20000,
) -> tuple[Counter[str], dict[str, str]]:
    """Load post-injection window logs and return (event_id -> count, event_id -> text)."""
    case_dir = DATA_DIR / case_id
    parquet_path = case_dir / "logs.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing {parquet_path}")

    df = pd.read_parquet(parquet_path, columns=["timestamp", "container_name", "message"])
    inject_file = case_dir / "inject_time.txt"
    if inject_file.is_file():
        text = inject_file.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            inject_ts = float(text.splitlines()[0].strip())
            win = df[(df["timestamp"] >= inject_ts) & (df["timestamp"] <= inject_ts + post_sec)]
            if not win.empty:
                df = win

    if len(df) > max_rows:
        step = max(1, len(df) // max_rows)
        df = df.iloc[::step].head(max_rows)

    counts: Counter[str] = Counter()
    eid_text: dict[str, str] = {}
    for svc, msg in zip(df["container_name"].astype(str), df["message"].astype(str)):
        tmpl = normalize_template(msg)
        eid = template_to_event_id(svc, tmpl)
        counts[eid] += 1
        if eid not in eid_text:
            eid_text[eid] = f"{svc} {tmpl}"
    return counts, eid_text


def _compute_idf(train_counts: dict[str, Counter[str]], idf_threshold: float) -> dict[str, float]:
    n_cases = max(1, len(train_counts))
    df_counter: Counter[str] = Counter()
    for cnt in train_counts.values():
        for eid in cnt:
            df_counter[eid] += 1
    idf: dict[str, float] = {}
    for eid, df_val in df_counter.items():
        val = math.log10(n_cases / max(1, df_val))
        idf[eid] = val if val > idf_threshold else 0.0
    # If threshold zeroed everything on a homogeneous fold, relax to 0.0
    if not any(v > 0.0 for v in idf.values()):
        for eid, df_val in df_counter.items():
            idf[eid] = max(0.0, math.log10(n_cases / max(1, df_val)))
    return idf


def _build_local_template_embeddings(
    train_eids: list[str],
    eid_text: dict[str, str],
    embedding_size: int = 48,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit 48-d template embeddings strictly on training-fold templates (TF-IDF + SVD)."""
    if not train_eids:
        return {}
    texts = [eid_text.get(eid, eid) for eid in train_eids]
    vec = TfidfVectorizer(max_features=512, ngram_range=(1, 1), sublinear_tf=True)
    X = vec.fit_transform(texts)
    n_comp = min(embedding_size, max(1, X.shape[0] - 1), max(1, X.shape[1] - 1))
    if n_comp >= 1 and X.shape[0] >= 2 and X.shape[1] >= 2:
        svd = TruncatedSVD(n_components=n_comp, random_state=seed, n_iter=3)
        reduced = svd.fit_transform(X)
    else:
        reduced = X.toarray()[:, :embedding_size]
    if reduced.shape[1] < embedding_size:
        pad = np.zeros((reduced.shape[0], embedding_size - reduced.shape[1]), dtype=float)
        reduced = np.hstack([reduced, pad])
    return {eid: reduced[i].astype(float) for i, eid in enumerate(train_eids)}


def _pool_logkg_embedding(
    cnt: Counter[str],
    idf: dict[str, float],
    emb: dict[str, np.ndarray],
    embedding_size: int = 48,
) -> np.ndarray:
    """Exact FOLR-weighted pooling from experiments/LogKG-main/code/model.py."""
    vec = np.zeros(embedding_size, dtype=float)
    important_count = 0
    weighted_terms: list[tuple[str, int]] = []
    for eid, freq in cnt.items():
        if eid not in idf or eid not in emb:
            continue
        w = idf[eid]
        if w != 0.0:
            important_count += freq
            weighted_terms.append((eid, freq))
    if important_count == 0:
        return vec
    for eid, freq in weighted_terms:
        vec += (freq / important_count) * idf[eid] * emb[eid]
    return vec


def _get_centroid_index(cluster_emb: np.ndarray) -> int:
    n = cluster_emb.shape[0]
    if n <= 1:
        return 0
    d = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(la.norm(cluster_emb[i, :] - cluster_emb[j, :]))
            d[i, j] = dist
            d[j, i] = dist
    return int(np.argmin(np.sum(d, axis=1)))


def _fit_predict_logkg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    idf_tag: str,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], bool]:
    """Run LogKG's OPTICS + centroid labeling + RandomForestClassifier.

    Returns (proba_matrix, class_labels, used_optics_labels).
    """
    used_optics = False
    fit_X, fit_y = X_train, y_train

    # OPTICS requires non-zero vectors for cosine distance
    nonzero_mask = np.linalg.norm(X_train, axis=1) > 1e-12
    if int(nonzero_mask.sum()) >= 6:
        try:
            X_nz = X_train[nonzero_mask]
            y_nz = y_train[nonzero_mask]
            clusterer = OPTICS(min_samples=3, metric="cosine", xi=0.05, algorithm="brute")
            clusters = clusterer.fit_predict(X_nz)
            max_c = int(np.max(clusters))
            if max_c >= 0:
                assigned = np.full(len(clusters), "", dtype=object)
                for c in range(max_c + 1):
                    idx = np.where(clusters == c)[0]
                    if len(idx) == 0:
                        continue
                    c_idx = idx[_get_centroid_index(X_nz[idx])]
                    assigned[idx] = y_nz[c_idx]
                valid = assigned != ""
                unique_labels = set(assigned[valid].tolist())
                if len(unique_labels) >= 2:
                    fit_X = X_nz[valid]
                    fit_y = assigned[valid]
                    used_optics = True
        except Exception:
            used_optics = False

    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    clf.fit(fit_X, fit_y)
    probs = clf.predict_proba(X_test)
    classes = [str(c) for c in clf.classes_]
    return probs, classes, used_optics


def run_evaluation(idf_threshold: float = 0.4, embedding_size: int = 48, limit: int | None = None) -> None:
    t_start = time.perf_counter()
    feas_df = pd.read_csv(FEAS_CSV)
    sample_df = pd.read_csv(SAMPLE_CSV)
    sample_ids = set(sample_df["case"].astype(str).tolist())

    # Only matched cases where root has logs and valid_real is True
    pool = feas_df[(feas_df["root_in_logs"] == True) & (feas_df["valid_real"] == True)].copy()  # noqa: E712
    pool = pool.reset_index(drop=True)

    # Persist anonymous mapping for sample cases
    sample_rows = pool[pool["case"].isin(sample_ids)].sort_values(["system", "tier", "case"]).reset_index(drop=True)
    id_map: dict[str, str] = {}
    with OUT_ID_MAP.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["anon_id", "case_id", "system", "fault", "true_root"])
        w.writeheader()
        for i, r in enumerate(sample_rows.itertuples(index=False), start=1):
            aid = f"incident_{i:03d}"
            id_map[str(r.case)] = aid
            w.writerow({"anon_id": aid, "case_id": r.case, "system": r.system, "fault": r.fault, "true_root": r.root})

    # If --limit is specified, run a fast smoke test on just the first N sample cases + same-system train pool
    if limit is not None:
        target_cases = set(sample_rows["case"].head(limit).tolist())
    else:
        target_cases = set(pool["case"].tolist())

    # Pre-extract anonymized template counts for every case in pool
    print(f"Extracting normalized log templates for {len(pool)} matched cases (100% local, $0 cost)...")
    case_counts: dict[str, Counter[str]] = {}
    global_eid_text: dict[str, str] = {}
    extract_sec: dict[str, float] = {}
    for idx, r in enumerate(pool.itertuples(index=False), start=1):
        cid = str(r.case)
        if limit is not None and r.system not in set(pool[pool["case"].isin(target_cases)]["system"]):
            continue
        t0 = time.perf_counter()
        cnt, etxt = load_case_template_counts(cid)
        case_counts[cid] = cnt
        global_eid_text.update(etxt)
        extract_sec[cid] = time.perf_counter() - t0
        if idx % 50 == 0:
            print(f"  parsed {idx}/{len(pool)} cases ({time.perf_counter() - t_start:.1f}s)", flush=True)

    results: list[dict[str, Any]] = []
    fault_y_true: list[str] = []
    fault_y_pred: list[str] = []
    optics_hits = 0
    total_folds = 0

    # Strict grouped CV per system: group = (root, fault) so repetitions never straddle train/test
    for system in sorted(pool["system"].unique().tolist()):
        sys_df = pool[pool["system"] == system].copy()
        sys_df = sys_df[sys_df["case"].isin(case_counts.keys())].reset_index(drop=True)
        if sys_df.empty:
            continue

        sys_df["group"] = sys_df["root"].astype(str) + "__" + sys_df["fault"].astype(str)
        unique_groups = sorted(sys_df["group"].unique().tolist())

        for grp in unique_groups:
            test_sub = sys_df[sys_df["group"] == grp]
            if not any(c in target_cases for c in test_sub["case"].astype(str)):
                continue
            train_sub = sys_df[sys_df["group"] != grp]
            if train_sub.empty:
                continue

            fold_t0 = time.perf_counter()
            train_cids = train_sub["case"].astype(str).tolist()
            test_cids = test_sub["case"].astype(str).tolist()

            train_counts = {c: case_counts[c] for c in train_cids}
            idf = _compute_idf(train_counts, idf_threshold=idf_threshold)
            # Only embed templates with non-zero IDF weight (exact LogKG FOLR pruning!)
            train_eids = sorted(eid for eid, w in idf.items() if w > 0.0)
            emb = _build_local_template_embeddings(train_eids, global_eid_text, embedding_size=embedding_size)

            X_train = np.vstack([_pool_logkg_embedding(case_counts[c], idf, emb, embedding_size) for c in train_cids])
            X_test = np.vstack([_pool_logkg_embedding(case_counts[c], idf, emb, embedding_size) for c in test_cids])

            # 1) Root-cause service localization (for apples-to-apples comparison)
            y_train_svc = train_sub["root"].astype(str).to_numpy()
            probs, classes, used_optics = _fit_predict_logkg(X_train, y_train_svc, X_test, f"{system}:{grp}")
            total_folds += 1
            if used_optics:
                optics_hits += 1

            # 2) Native LogKG task: fault-type classification
            y_train_flt = train_sub["fault"].astype(str).to_numpy()
            f_probs, f_classes, _ = _fit_predict_logkg(X_train, y_train_flt, X_test, f"{system}:{grp}:fault")
            fold_dt = (time.perf_counter() - fold_t0) / max(1, len(test_cids))

            for i, r in enumerate(test_sub.itertuples(index=False)):
                cid = str(r.case)
                if cid not in target_cases:
                    continue
                order = np.argsort(-probs[i])
                ranked = [classes[j] for j in order]
                f_pred = f_classes[int(np.argmax(f_probs[i]))]
                fault_y_true.append(str(r.fault))
                fault_y_pred.append(f_pred)

                results.append(
                    {
                        "case_id": cid,
                        "system": str(r.system),
                        "fault": str(r.fault),
                        "true_root": str(r.root),
                        "pred_rank_list": "|".join(ranked),
                        "top1_pred": ranked[0] if ranked else "",
                        "runtime_sec": round(extract_sec.get(cid, 0.0) + fold_dt, 3),
                        "status": "ok",
                        "error": "",
                    }
                )

    res_df = pd.DataFrame(results, columns=OUTPUT_COLUMNS).sort_values(["system", "case_id"]).reset_index(drop=True)
    if limit is not None:
        print(f"\n[SMOKE TEST] Completed {len(res_df)} case(s):")
        print(res_df.to_string(index=False))
        return

    res_df.to_csv(OUT_FULL_CSV, index=False)
    sample_out = res_df[res_df["case_id"].isin(sample_ids)].reset_index(drop=True)
    sample_out.to_csv(OUT_SAMPLE_CSV, index=False)

    fault_acc = float(accuracy_score(fault_y_true, fault_y_pred)) if fault_y_true else 0.0
    fault_f1 = float(f1_score(fault_y_true, fault_y_pred, average="macro")) if fault_y_true else 0.0
    fault_summary = {
        "n_cases_full": len(res_df),
        "n_cases_sample": len(sample_out),
        "embedding_size": embedding_size,
        "idf_threshold": idf_threshold,
        "total_folds": total_folds,
        "optics_labeled_folds": optics_hits,
        "fallback_rf_folds": total_folds - optics_hits,
        "native_fault_accuracy": round(fault_acc, 4),
        "native_fault_macro_f1": round(fault_f1, 4),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "llm_calls": 0,
        "api_cost_usd": 0.0,
    }
    OUT_FAULT_JSON.write_text(json.dumps(fault_summary, indent=2), encoding="utf-8")

    print(f"\nSaved full LogKG results   ({len(res_df)} cases): {OUT_FULL_CSV}")
    print(f"Saved sample LogKG results ({len(sample_out)} cases): {OUT_SAMPLE_CSV}")
    print(f"Saved anonymous ID map: {OUT_ID_MAP}")
    print(f"Saved fault summary   : {OUT_FAULT_JSON}")
    print(f"OPTICS folds: {optics_hits}/{total_folds} | Native fault acc: {fault_acc*100:.1f}% (Macro-F1: {fault_f1:.3f})")
    print(f"Total runtime: {fault_summary['total_runtime_sec']:.1f}s | LLM calls: 0 | Cost: $0.00")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local, leak-free LogKG evaluation on RCAEval RE2.")
    parser.add_argument("--idf-threshold", type=float, default=0.4)
    parser.add_argument("--embedding-size", type=int, default=48)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test on first N sample cases only.")
    args = parser.parse_args()
    run_evaluation(idf_threshold=args.idf_threshold, embedding_size=args.embedding_size, limit=args.limit)


if __name__ == "__main__":
    main()
