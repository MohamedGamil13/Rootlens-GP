import argparse
import difflib
import json
import os
import re
import sys
import warnings
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CASE_RE = re.compile(r"^(re[123](?:ob|ss|tt))_(.+?)_(cpu|delay|disk|loss|mem|socket)_(\d+)$")

ERR = re.compile(
    r"\b(?:error|exception|fail|failed|failure|timeout|timed out|refused|denied|"
    r"unavailable|panic|fatal|crash|oom|killed|abort|throttled)\b",
    re.I,
)
CONT_PAT = r"^(?:\s+at\s+|\t|Caused by:|Suppressed:|\.\.\.\s+\d+\s+more)"
NUM = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"
    r"|\b[0-9a-f]{16,}\b"
    r"|0x[0-9a-f]+"
    r"|\b\d+(?:\.\d+)?\b",
    re.I,
)

METHOD_COL = {
    "random": "s_random",
    "err_count": "s_err_count",
    "err_delta": "s_err_delta",
    "new_tpl": "s_new_tpl",
    "vol_change": "s_vol_change",
    "earliest": "s_earliest",
    "combined_case": "s_combined_case",
    "combined_norm": "s_combined_norm",
}
FEATS = ["err_delta", "new_tpl", "vol_change"]


def mask(s):
    return NUM.sub("<*>", s)


# --------------------------------------------------------------------------- #
# per-case feature extraction
# --------------------------------------------------------------------------- #
def process_case(job):
    folder, system, root, fault, rep, eps = job
    name = os.path.basename(folder)
    try:
        # 1. قراءة الأعمدة المطلوبة فقط لتقليل استهلاك الـ RAM وتسريع القراءة
        df = pd.read_parquet(
            os.path.join(folder, "logs.parquet"),
            columns=["timestamp", "container_name", "message"],
        )
        with open(os.path.join(folder, "inject_time.txt"), encoding="utf-8") as f_inj:
            inject = float(f_inj.read().strip())

        t = pd.to_numeric(df["timestamp"], errors="coerce")
        ok = t.notna()
        df, t = df.loc[ok], t[ok]
        if len(t) == 0:
            raise ValueError("no valid timestamps")
        if t.median() > 1e12:  # ms -> s
            t = t / 1000.0
        d = pd.DataFrame(
            {
                "t": t.values.astype(float),
                "svc": df["container_name"].astype(str).values,
                "msg": df["message"].astype(str).values,
            }
        )

        # drop stack-trace continuation lines (keeps the first line of each event)
        is_cont = d["msg"].str.match(CONT_PAT)
        n_cont = int(is_cont.sum())
        d = d.loc[~is_cont].reset_index(drop=True)

        # 2. استخراج السطور المميزة وتطبيق الـ Regex والـ Masking عليها مرة واحدة فقط
        first = d["msg"].str.split("\n").str[0]
        uniq = pd.unique(first)

        err_map = dict(zip(uniq, (bool(ERR.search(u)) for u in uniq)))
        tpl_map = dict(zip(uniq, map(mask, uniq)))

        d["is_err"] = first.map(err_map)
        d["tpl"] = first.map(tpl_map)

        tmin, tmax = d["t"].min(), d["t"].max()
        base_min = max(inject - tmin, 60.0) / 60.0
        fault_min = max(tmax - inject, 60.0) / 60.0

        # normal-period template churn
        pre_drift = np.nan
        pre = d[d["t"] < inject]
        if len(pre) > 100:
            cut = tmin + 0.8 * (inject - tmin)
            early, late = set(pre.loc[pre["t"] < cut, "tpl"]), set(pre.loc[pre["t"] >= cut, "tpl"])
            if late:
                pre_drift = 100.0 * len(late - early) / len(late)

        rows = []
        for svc, g in d.groupby("svc", sort=False):
            b, f = g[g["t"] < inject], g[g["t"] >= inject]
            base_tpl = set(b["tpl"])
            new_mask = ~f["tpl"].isin(base_tpl)
            rate_b, rate_f = len(b) / base_min, len(f) / fault_min
            anom = f[f["is_err"] | new_mask]
            rows.append(
                {
                    "case": name,
                    "system": system,
                    "root": root,
                    "fault": fault,
                    "service": svc,
                    "err_count": float(f["is_err"].sum()),
                    "err_delta": float(f["is_err"].sum() / fault_min - b["is_err"].sum() / base_min),
                    "new_tpl": float(f.loc[new_mask, "tpl"].nunique()),
                    "vol_change": float(abs(np.log2((rate_f + eps) / (rate_b + eps)))),
                    "lag": float(anom["t"].min() - inject) if len(anom) else np.inf,
                }
            )
        diag = {
            "case": name,
            "system": system,
            "root": root,
            "fault": fault,
            "n_lines": int(len(d)),
            "n_cont_dropped": n_cont,
            "pre_drift_pct": pre_drift,
            "containers": sorted({r["service"] for r in rows}),
            "error": None,
        }
        return rows, diag
    except Exception as e:
        return [], {
            "case": name,
            "system": system,
            "root": root,
            "fault": fault,
            "containers": [],
            "error": repr(e),
        }


# --------------------------------------------------------------------------- #
# scoring / evaluation
# --------------------------------------------------------------------------- #
def add_scores(feat):
    feat["s_random"] = 0.0
    feat["s_err_count"] = feat["err_count"]
    feat["s_err_delta"] = feat["err_delta"]
    feat["s_new_tpl"] = feat["new_tpl"]
    feat["s_vol_change"] = feat["vol_change"]
    feat["s_earliest"] = np.where(np.isinf(feat["lag"]), -1e12, -feat["lag"])

    for c in FEATS:  # per-case z-score across services
        g = feat.groupby("case")[c]
        feat["z_" + c] = (feat[c] - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-9)
    feat["s_combined_case"] = feat[["z_" + c for c in FEATS]].mean(axis=1)

    for c in FEATS:  # per-(system, service) z-score across cases
        g = feat.groupby(["system", "service"])[c]
        feat["n_" + c] = (feat[c] - g.transform("mean")) / (g.transform("std").fillna(0) + 0.1)
    feat["s_combined_norm"] = feat[["n_" + c for c in FEATS]].mean(axis=1)
    return feat


def tie_stats(sc, i):
    """Expected Top-1, Top-3, MRR of item i under uniform random tie-breaking."""
    s = sc[i]
    g = int((sc > s).sum())
    e = int((sc == s).sum()) - 1
    n = e + 1
    pk = lambda k: min(max((k - g) / n, 0.0), 1.0)
    pos = np.arange(g + 1, g + e + 2)
    return pk(1), pk(3), float((1.0 / pos).mean())


def evaluate(feat, diag_df):
    out = []
    for case, g in feat.groupby("case", sort=False):
        svcs = g["service"].values
        root = g["root"].iloc[0]
        ridx = np.where(svcs == root)[0]
        for m, col in METHOD_COL.items():
            sc = g[col].values.astype(float)
            if len(ridx):
                p1, p3, mrr = tie_stats(sc, ridx[0])
            else:
                p1 = p3 = mrr = 0.0
            tops = svcs[sc == sc.max()]
            out.append(
                {
                    "case": case,
                    "system": g["system"].iloc[0],
                    "fault": g["fault"].iloc[0],
                    "root": root,
                    "method": m,
                    "n_cand": len(svcs),
                    "root_in_logs": bool(len(ridx)),
                    "p1": p1,
                    "p3": p3,
                    "mrr": mrr,
                    "top_pred": tops[0] if len(tops) == 1 else f"TIE({len(tops)})",
                }
            )
    return pd.DataFrame(out)


def fmt_table(sub):
    order = list(METHOD_COL)
    t = (
        sub.groupby("method")
        .agg(n=("case", "nunique"), top1=("p1", "mean"), top3=("p3", "mean"), mrr=("mrr", "mean"))
        .reindex(order)
    )
    t["top1"] = (t["top1"] * 100).round(1)
    t["top3"] = (t["top3"] * 100).round(1)
    t["mrr"] = t["mrr"].round(3)
    return t.to_string()


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=".")
    ap.add_argument("--audit", default="audit_report.json", help="audit_report.json (adds root_visible split)")
    ap.add_argument("--systems", nargs="*", default=None, help="e.g. re2ob re2ss re2tt")
    ap.add_argument("--sample", type=int, default=None, help="evenly sample N cases per system")
    ap.add_argument("--workers", type=int, default=min(6, max(1, cpu_count() - 1)))
    ap.add_argument("--eps", type=float, default=0.1, help="log-rate guard (lines/min)")
    ap.add_argument("--out", default="baseline")
    args = ap.parse_args()

    jobs_by_sys = {}
    for d in sorted(os.listdir(args.base_dir)):
        p = os.path.join(args.base_dir, d)
        m = CASE_RE.match(d)
        if not (m and os.path.isdir(p) and os.path.exists(os.path.join(p, "logs.parquet"))):
            continue
        system, root, fault, rep = m.groups()
        if args.systems and system not in args.systems:
            continue
        jobs_by_sys.setdefault(system, []).append((p, system, root, fault, rep, args.eps))

    jobs = []
    for s, js in jobs_by_sys.items():
        if args.sample and args.sample < len(js):
            idx = np.linspace(0, len(js) - 1, args.sample).round().astype(int)
            js = [js[i] for i in sorted(set(idx))]
        jobs += js
    if not jobs:
        sys.exit("No case folders found.")
    print(f"Processing {len(jobs)} cases with {args.workers} worker(s)...")

    all_rows, diags = [], []
    if args.workers > 1:
        with Pool(args.workers) as pool:
            it = pool.imap_unordered(process_case, jobs)
            for i, (rows, diag) in enumerate(it, 1):
                all_rows += rows
                diags.append(diag)
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            rows, diag = process_case(job)
            all_rows += rows
            diags.append(diag)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)

    diag_df = pd.DataFrame(diags)
    errs = diag_df[diag_df["error"].notna()]
    if len(errs):
        print(f"\n[!] {len(errs)} case(s) failed:")
        print(errs[["case", "error"]].to_string(index=False))
    if not all_rows:
        sys.exit("No features computed.")

    feat = add_scores(pd.DataFrame(all_rows))
    res = evaluate(feat, diag_df)

    # optional join with the old audit
    vis = {}
    if args.audit and os.path.exists(args.audit):
        with open(args.audit, encoding="utf-8") as f_aud:
            for r in json.load(f_aud):
                vis[r["case"]] = bool(r.get("root_visible", False))
    res["visible"] = res["case"].map(lambda c: vis.get(c, None))

    # ----------------------------------------------------------------- report
    print_section("1. ALL CASES (root service missing from logs counts as a miss)")
    for s, sub in res.groupby("system"):
        print(f"\n[{s}]  cases={sub['case'].nunique()}  avg candidates={sub.drop_duplicates('case')['n_cand'].mean():.1f}")
        print(fmt_table(sub))

    print_section("2. MATCHED ONLY (root service name exists in logs)")
    matched = res[res["root_in_logs"]]
    for s, sub in matched.groupby("system"):
        print(f"\n[{s}]  cases={sub['case'].nunique()}  (excluded: {res[(res.system==s)&(~res.root_in_logs)]['case'].nunique()})")
        print(fmt_table(sub))

    if vis:
        print_section("3. MATCHED ONLY, SPLIT BY audit root_visible")
        for (s, v), sub in matched.groupby(["system", "visible"]):
            print(f"\n[{s}] root_visible={v}  cases={sub['case'].nunique()}")
            print(fmt_table(sub))

    print_section("4. MATCHED ONLY, SPLIT BY FAULT TYPE (best methods only)")
    keep = ["random", "err_delta", "earliest", "combined_case", "combined_norm"]
    for (s, f), sub in matched[matched["method"].isin(keep)].groupby(["system", "fault"]):
        row = sub.groupby("method")["p1"].mean().reindex(keep) * 100
        print(f"[{s}] {f:6} n={sub['case'].nunique():2}  " + "  ".join(f"{k}={row[k]:5.1f}" for k in keep))

    print_section("5. WHAT DOES EACH METHOD KEEP PREDICTING? (top-3 predictions per system)")
    for m in ["err_delta", "earliest", "combined_case", "combined_norm"]:
        for s, sub in res[res["method"] == m].groupby("system"):
            vc = sub["top_pred"].value_counts().head(3)
            print(f"  [{s}] {m:14} " + ", ".join(f"{k}:{v}" for k, v in vc.items()))
    print("  -> if one service dominates, the method is mostly predicting a noisy service, not the fault.")

    print_section("6. EXTRA DATA CHECKS")
    print("a) Template churn in the NORMAL period (last 20% of pre-injection window vs earlier).")
    print("   High values = 'new template' is a weak anomaly signal even without any fault.")
    print(diag_df.groupby("system")["pre_drift_pct"].agg(["mean", "median", "max"]).round(1).to_string())
    print("\nb) Stack-trace continuation lines dropped per case (mean):")
    print(diag_df.groupby("system")["n_cont_dropped"].mean().round(0).to_string())

    miss = diag_df[(diag_df["error"].isna()) & (~diag_df.apply(lambda r: r["root"] in r["containers"], axis=1))]
    print(f"\nc) Cases whose root service is NOT a container name in the logs: {len(miss)}")
    for _, r in miss.head(12).iterrows():
        close = difflib.get_close_matches(r["root"], r["containers"], n=2, cutoff=0.4)
        print(f"   {r['case']:38} root='{r['root']}'  closest={close}  n_containers={len(r['containers'])}")
    if len(miss) > 12:
        print(f"   ... and {len(miss) - 12} more (see {args.out}_unmatched.csv)")
    miss[["case", "system", "root", "fault", "containers"]].to_csv(f"{args.out}_unmatched.csv", index=False)

    # ----------------------------------------------------------------- save
    res.to_csv(f"{args.out}_per_case.csv", index=False)
    feat.drop(columns=[c for c in feat.columns if c.startswith(("z_", "n_"))]).to_csv(
        f"{args.out}_features.csv", index=False
    )
    print(f"\nSaved: {args.out}_per_case.csv, {args.out}_features.csv, {args.out}_unmatched.csv")


if __name__ == "__main__":
    main()