#!/usr/bin/env python3
"""
RootLens - How far can LOG-ONLY root-cause analysis go on RCAEval-style data?

Each case folder (e.g. re2ob_checkoutservice_cpu_1/) needs:
    logs.parquet      (timestamp, container_name, message)
    inject_time.txt

The script answers five questions
---------------------------------
1. COVERAGE   : does the root service even have logs?
2. DETECTABLE : does the root's logs change MORE than that service's own normal
                fluctuation (placebo-calibrated)?  -> tiers A..E per case
3. NOISE      : with NO fault, how many services look "anomalous" anyway?
4. METHODS    : how good are simple, placebo-adjusted rankers vs. the PRIOR
                (the right baseline: root is always one of 5 services/system)?
5. CEILING    : upper/lower bounds on Top-1 / Top-3 for logs-only RCA.

How the placebo works (no labels needed)
----------------------------------------
Time is cut into blocks of W minutes around the injection (default W=3):

    B-4  B-3  B-2  B-1 | B0  B1          (| = injection)
    -------- pre ------|--- post --

A "score" of a block = how much it differs from the 2 blocks before it
(line-count change, extra error lines/min, new templates).
  real score  = max over B0, B1   (references = B-2,B-1  -> normal behaviour)
  null score  = max over B-2, B-1 (references = the 2 blocks before each)
The null score is what the SAME service does when NOTHING happens. A service is
"flagged" only if its real score beats (a) a pooled null quantile and (b) its
own null score.  Same window sizes on both sides -> a fair comparison.
Limitation: only the first 2*W minutes after the injection are scanned.

Ceilings reported (all label-based, on this dataset)
----------------------------------------------------
 hard        root service has logs at all (absolute ceiling for any log-based method)
 detectable  root's own logs are flagged at the chosen sensitivity. NOT a strict bound:
             rankers can still win on sub-threshold signals. It is a conservative reference.
 any         at least one service is flagged (what propagation reasoning could in theory use)
 flag&guess  expected Top-1 if you pick uniformly among flagged services
 heuristics  best simple ranker
 learned     gradient-boosting / logistic ranker, grouped CV and leave-one-system-out
 oracle      best-of-N heuristics chosen per case WITH the label (optimistic upper bound
             for THESE features; beating it needs new information: topology, traces, metrics)

Usage
-----
    python logs_feasibility.py --base-dir .
    python logs_feasibility.py --base-dir . --reuse        # reuse feas_features.csv/feas_cases.csv
    python logs_feasibility.py --base-dir . --systems re2ob --sample 15
"""
import argparse
import math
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
    r"|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b|\b[0-9a-f]{16,}\b|0x[0-9a-f]+|\b\d+(?:\.\d+)?\b",
    re.I,
)
F = ["vol", "err", "nov"]
REPORT = []


def mask(s):
    return NUM.sub("<*>", s)


def emit(text=""):
    print(text)
    REPORT.append(str(text))


def head(title):
    emit("\n" + "=" * 90)
    emit(title)
    emit("=" * 90)


# =========================================================================== #
# 1. per-case feature extraction
# =========================================================================== #
def process_case(job):
    folder, system, root, fault, rep, W = job
    name = os.path.basename(folder)
    base_diag = {"case": name, "system": system, "root": root, "fault": fault, "error": None}
    try:
        df = pd.read_parquet(
            os.path.join(folder, "logs.parquet"), columns=["timestamp", "container_name", "message"]
        )
        with open(os.path.join(folder, "inject_time.txt"), encoding="utf-8") as fh:
            inject = float(fh.read().strip())
        t = pd.to_numeric(df["timestamp"], errors="coerce")
        ok = t.notna()
        df, t = df.loc[ok], t[ok]
        if len(t) == 0:
            raise ValueError("no valid timestamps")
        if t.median() > 1e12:
            t = t / 1000.0
        d = pd.DataFrame(
            {"t": t.values.astype(float),
             "svc": df["container_name"].astype(str).values,
             "msg": df["message"].astype(str).values}
        )
        is_cont = d["msg"].str.match(CONT_PAT)
        n_cont = int(is_cont.sum())
        d = d.loc[~is_cont].reset_index(drop=True)

        first = d["msg"].str.split("\n").str[0]
        uniq = pd.unique(first)
        err_map = {u: bool(ERR.search(u)) for u in uniq}
        tpl_map = {u: mask(u) for u in uniq}
        d["is_err"] = first.map(err_map).values
        d["tpl_id"] = pd.factorize(first.map(tpl_map))[0]

        tmin, tmax = float(d["t"].min()), float(d["t"].max())
        e = {k: inject + k * W for k in range(-4, 3)}
        tol = 0.1 * W
        valid = {
            "n2": tmin <= e[-4] + tol,
            "n1": tmin <= e[-3] + tol,
            "r0": tmax >= e[1] - tol and tmin <= e[-2] + tol,
            "r1": tmax >= e[2] - tol and tmin <= e[-2] + tol,
        }
        nulls = [("n1", (e[-1], e[0]), (e[-3], e[-1])), ("n2", (e[-2], e[-1]), (e[-4], e[-2]))]
        reals = [("r0", (e[0], e[1]), (e[-2], e[0])), ("r1", (e[1], e[2]), (e[-2], e[0]))]
        Wm = W / 60.0

        rows = []
        for svc, g in d.groupby("svc", sort=False):
            g = g.sort_values("t", kind="stable")
            tt = g["t"].values
            codes = g["tpl_id"].values
            errs = g["is_err"].values.astype(np.int64)
            cum = np.concatenate([[0], np.cumsum(errs)])
            ix = lambda x: int(np.searchsorted(tt, x, side="left"))

            def stat(test, ref):
                ta, tb, ra, rb = ix(test[0]), ix(test[1]), ix(ref[0]), ix(ref[1])
                n_t, n_r = tb - ta, rb - ra
                e_t, e_r = cum[tb] - cum[ta], cum[rb] - cum[ra]
                vol = abs(math.log2((n_t + 1) / (n_r / 2.0 + 1)))
                err = max(e_t - e_r / 2.0, 0.0) / Wm
                nov = len(set(codes[ta:tb].tolist()) - set(codes[ra:rb].tolist()))
                return vol, err, nov

            out = {}
            for tag, blocks in (("real", reals), ("null", nulls)):
                vals = [stat(te, rf) for key, te, rf in blocks if valid[key]]
                for j, f in enumerate(F):
                    out[f"{tag}_{f}"] = max(v[j] for v in vals) if vals else np.nan

            ia = ix(inject)
            post_t, post_c, post_e = tt[ia:], codes[ia:], errs[ia:].astype(bool)
            if len(post_t):
                newm = np.ones(len(post_t), bool) if ia == 0 else ~np.isin(post_c, codes[:ia])
                an = post_e | newm
                lag = float(post_t[an][0] - inject) if an.any() else np.inf
            else:
                lag = np.inf
            rows.append({"case": name, "system": system, "root": root, "fault": fault, "service": svc,
                         "is_root": svc == root, "lag": lag, "n_pre": ia, "n_post": len(tt) - ia, **out})

        diag = {**base_diag, "n_lines": int(len(d)), "n_cont_dropped": n_cont, "n_services": len(rows),
                "pre_min": (inject - tmin) / 60.0, "post_min": (tmax - inject) / 60.0,
                **{f"v_{k}": bool(v) for k, v in valid.items()}}
        return rows, diag
    except Exception as ex:
        return [], {**base_diag, "error": repr(ex)}


# =========================================================================== #
# 2. flags, scores, tiers
# =========================================================================== #
def zin(x, by):
    g = x.groupby(by)
    return ((x - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-9)).fillna(0)


def add_flags_and_scores(feat, q, floors, cases):
    thr = {}
    for s, g in feat.groupby("system"):
        for f in F:
            x = g["null_" + f].dropna()
            thr[(s, f)] = max(float(x.quantile(q)) if len(x) else np.inf, floors[f])
    for f in F:
        feat["thr_" + f] = feat["system"].map(lambda s: thr[(s, f)])
        own = feat["null_" + f].fillna(0)
        feat["flag_" + f] = (feat["real_" + f] > feat["thr_" + f]) & (feat["real_" + f] > own)
        feat["ex_" + f] = feat["real_" + f].fillna(0) - own
        feat["nullflag_" + f] = feat["null_" + f] > floors[f]
        feat["real_" + f] = feat["real_" + f].fillna(0)
    feat["flag_any"] = feat[["flag_" + f for f in F]].any(axis=1)
    feat["nullflag_any"] = feat[["nullflag_" + f for f in F]].any(axis=1)
    feat["n_flag_case"] = feat.groupby("case")["flag_any"].transform("sum")

    for f in F:
        feat["z_ex_" + f] = zin(feat["ex_" + f], feat["case"])
        feat["z_raw_" + f] = zin(feat["real_" + f], feat["case"])
        feat["pct_ex_" + f] = feat.groupby("case")["ex_" + f].rank(pct=True)

    S = {}
    S["random"] = np.zeros(len(feat))
    rootset = cases.groupby("system")["root"].unique().to_dict()
    feat["in_rootset"] = [sv in set(rootset.get(sy, [])) for sv, sy in zip(feat["service"], feat["system"])]
    S["prior_rootset"] = feat["in_rootset"].astype(float).values
    S["raw_err"] = feat["real_err"].values
    S["raw_vol"] = feat["real_vol"].values
    S["raw_nov"] = feat["real_nov"].values
    S["raw_combined"] = feat[["z_raw_" + f for f in F]].mean(axis=1).values
    S["adj_err"] = feat["ex_err"].values
    S["adj_vol"] = feat["ex_vol"].values
    S["adj_nov"] = feat["ex_nov"].values
    S["adj_combined"] = feat[["z_ex_" + f for f in F]].mean(axis=1).values
    S["flag_guess"] = feat["flag_any"].astype(float).values
    lag = np.where(np.isinf(feat["lag"].values), 1e9, feat["lag"].values)
    S["flag_earliest"] = np.where(feat["flag_any"].values, -lag, -1e12)
    for k, v in S.items():
        feat["s_" + k] = v
    feat["lag_c"] = np.minimum(np.where(np.isinf(feat["lag"]), 1500.0, feat["lag"]), 1500.0)
    feat["lag_rank"] = feat.groupby("case")["lag_c"].rank(pct=True)
    feat["log_pre"] = np.log1p(feat["n_pre"])
    feat["log_post"] = np.log1p(feat["n_post"])
    return feat, thr, rootset


def build_cases(feat, cases):
    rr = feat[feat["is_root"]].set_index("case")
    c = cases.copy()
    c["root_in_logs"] = c["case"].isin(rr.index)
    c["root_flag"] = c["case"].map(rr["flag_any"]).fillna(False).astype(bool)
    nf = feat.groupby("case")["flag_any"].sum()
    c["n_flag"] = c["case"].map(nf).fillna(0).astype(int)
    c["n_other"] = c["n_flag"] - c["root_flag"].astype(int)
    c["valid_real"] = c["v_r0"] | c["v_r1"]

    def tier(r):
        if not r.root_in_logs:
            return "A_root_has_no_logs"
        if not r.valid_real:
            return "X_window_invalid"
        if r.root_flag:
            return "E_root_flagged_alone" if r.n_other == 0 else "D_root_flagged_among_others"
        return "B_silent_nothing_flagged" if r.n_flag == 0 else "C_root_silent_others_flagged"

    c["tier"] = c.apply(tier, axis=1)
    return c


# =========================================================================== #
# 3. evaluation
# =========================================================================== #
def tie_stats(sc, i):
    s = sc[i]
    g = int((sc > s).sum())
    e = int((sc == s).sum()) - 1
    n = e + 1
    pk = lambda k: min(max((k - g) / n, 0.0), 1.0)
    pos = np.arange(g + 1, g + e + 2)
    return pk(1), pk(3), float((1.0 / pos).mean())


def evaluate(feat, methods, cases):
    out = []
    meta = cases.set_index("case")
    for case, g in feat.groupby("case", sort=False):
        svcs = g["service"].values
        inroot = g["in_rootset"].values
        ridx = np.where(g["is_root"].values)[0]
        for mode in ("all", "rootset"):
            sel = np.ones(len(g), bool) if mode == "all" else inroot
            sv = svcs[sel]
            ri = np.where(g["is_root"].values[sel])[0]
            for m in methods:
                sc = g["s_" + m].values[sel].astype(float)
                p = tie_stats(sc, ri[0]) if len(ri) else (0.0, 0.0, 0.0)
                out.append((case, g["system"].iloc[0], g["fault"].iloc[0], meta.loc[case, "tier"],
                            mode, m, p[0], p[1], p[2]))
    return pd.DataFrame(out, columns=["case", "system", "fault", "tier", "mode", "method", "p1", "p3", "mrr"])


def add_missing_cases(res, cases, methods):
    """Cases where the root has no logs: every method scores 0 (they never rank the root)."""
    have = set(res["case"])
    add = []
    for _, r in cases[~cases["case"].isin(have) & cases["error"].isna()].iterrows():
        for mode in ("all", "rootset"):
            for m in methods:
                add.append((r["case"], r["system"], r["fault"], r["tier"], mode, m, 0.0, 0.0, 0.0))
    return pd.concat([res, pd.DataFrame(add, columns=res.columns)], ignore_index=True) if add else res


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pc(x):
    return f"{100 * x:5.1f}"


# =========================================================================== #
# 4. learned rankers (service-name agnostic)
# =========================================================================== #
XCOLS = (["real_" + f for f in F] + ["null_" + f for f in F] + ["ex_" + f for f in F] +
         ["z_ex_" + f for f in F] + ["pct_ex_" + f for f in F] + ["flag_" + f for f in F] +
         ["flag_any", "n_flag_case", "lag_c", "lag_rank", "log_pre", "log_post"])


def add_learned(feat, cases, seed=0):
    try:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        emit("[!] scikit-learn not installed -> learned rankers skipped (pip install scikit-learn)")
        return feat, []

    X = feat[XCOLS].astype(float).fillna(0.0).values
    y = feat["is_root"].astype(int).values
    matched = set(feat.loc[feat["is_root"], "case"])
    train_ok = feat["case"].isin(matched).values

    def mk(kind):
        if kind == "lr":
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"))
        return GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, random_state=seed)

    ccases = cases[cases["case"].isin(set(feat["case"]))].reset_index(drop=True)
    groups = (ccases["system"] + "|" + ccases["root"] + "|" + ccases["fault"]).values
    names = []
    for kind in ("lr", "gb"):
        cv = np.zeros(len(feat))
        lo = np.zeros(len(feat))
        k = min(5, len(set(groups)))
        if k >= 2:
            for tr_idx, te_idx in GroupKFold(n_splits=k).split(ccases, groups=groups):
                tr_cases, te_cases = set(ccases.loc[tr_idx, "case"]), set(ccases.loc[te_idx, "case"])
                trm = feat["case"].isin(tr_cases).values & train_ok
                tem = feat["case"].isin(te_cases).values
                if y[trm].sum() == 0:
                    continue
                cv[tem] = mk(kind).fit(X[trm], y[trm]).predict_proba(X[tem])[:, 1]
            feat[f"s_learned_{kind}_cv"] = cv
            names.append(f"learned_{kind}_cv")
        systems = sorted(feat["system"].unique())
        if len(systems) >= 2:
            for s in systems:
                trm = (feat["system"] != s).values & train_ok
                tem = (feat["system"] == s).values
                if y[trm].sum() == 0:
                    continue
                lo[tem] = mk(kind).fit(X[trm], y[trm]).predict_proba(X[tem])[:, 1]
            feat[f"s_learned_{kind}_loso"] = lo
            names.append(f"learned_{kind}_loso")
    return feat, names


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=".")
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--sample", type=int, default=None, help="evenly sample N cases per system")
    ap.add_argument("--workers", type=int, default=min(6, max(1, cpu_count() - 1)))
    ap.add_argument("--window-min", type=float, default=3.0, help="block length W in minutes")
    ap.add_argument("--quantile", type=float, default=0.99, help="null quantile used as flag threshold")
    ap.add_argument("--floor-vol", type=float, default=1.0, help="min |log2 count ratio| to flag")
    ap.add_argument("--floor-err", type=float, default=0.5, help="min extra error lines/min to flag")
    ap.add_argument("--floor-nov", type=float, default=3.0, help="min new templates to flag")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-ml", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="reuse <out>_features.csv / <out>_cases.csv")
    ap.add_argument("--out", default="feas")
    args = ap.parse_args()
    W = args.window_min * 60.0
    floors = {"vol": args.floor_vol, "err": args.floor_err, "nov": args.floor_nov}

    fpath, cpath = f"{args.out}_features.csv", f"{args.out}_cases.csv"
    if args.reuse and os.path.exists(fpath) and os.path.exists(cpath):
        feat, cases = pd.read_csv(fpath), pd.read_csv(cpath)
        if args.systems:
            feat, cases = feat[feat.system.isin(args.systems)], cases[cases.system.isin(args.systems)]
        feat["is_root"] = feat["is_root"].astype(bool)
        print(f"Reused {len(cases)} cases from {cpath}")
    else:
        by = {}
        for d in sorted(os.listdir(args.base_dir)):
            p = os.path.join(args.base_dir, d)
            m = CASE_RE.match(d)
            if not (m and os.path.isdir(p) and os.path.exists(os.path.join(p, "logs.parquet"))):
                continue
            s, root, fault, rep = m.groups()
            if args.systems and s not in args.systems:
                continue
            by.setdefault(s, []).append((p, s, root, fault, rep, W))
        jobs = []
        for s, js in by.items():
            if args.sample and args.sample < len(js):
                idx = np.linspace(0, len(js) - 1, args.sample).round().astype(int)
                js = [js[i] for i in sorted(set(idx))]
            jobs += js
        if not jobs:
            sys.exit("No case folders found.")
        print(f"Processing {len(jobs)} cases with {args.workers} worker(s) (W={args.window_min} min)...")
        rows, diags = [], []
        if args.workers > 1:
            with Pool(args.workers) as pool:
                for i, (r, dg) in enumerate(pool.imap_unordered(process_case, jobs), 1):
                    rows += r
                    diags.append(dg)
                    if i % 10 == 0 or i == len(jobs):
                        print(f"  {i}/{len(jobs)}", flush=True)
        else:
            for i, job in enumerate(jobs, 1):
                r, dg = process_case(job)
                rows += r
                diags.append(dg)
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}", flush=True)
        cases = pd.DataFrame(diags)
        bad = cases[cases["error"].notna()]
        if len(bad):
            print(f"\n[!] {len(bad)} case(s) failed:")
            print(bad[["case", "error"]].to_string(index=False))
        if not rows:
            sys.exit("No features computed.")
        feat = pd.DataFrame(rows)
        feat.to_csv(fpath, index=False)
        cases.to_csv(cpath, index=False)

    cases = cases[cases["error"].isna()].copy()
    for k in ["v_n1", "v_n2", "v_r0", "v_r1"]:
        cases[k] = cases[k].astype(bool)
    feat, thr, rootset = add_flags_and_scores(feat, args.quantile, floors, cases)
    cases = build_cases(feat, cases)
    N = len(cases)

    head("0. SETUP")
    emit(f"cases={N}  services/case (mean)={cases['n_services'].mean():.1f}  window W={args.window_min} min "
         f"(scans first {2 * args.window_min:.0f} min after injection)")
    emit("root-set per system (the only services that are ever the answer): " +
         "; ".join(f"{s}={len(v)}" for s, v in rootset.items()))
    emit(f"cases with a complete placebo (null) window: {int((cases.v_n1 & cases.v_n2).sum())}/{N};  "
         f"with a real window: {int(cases.valid_real.sum())}/{N}")
    emit("flag thresholds = max(null %.2f-quantile per system, floor):" % args.quantile)
    for s in sorted(feat.system.unique()):
        emit(f"   {s}: " + "  ".join(f"{f}>{thr[(s, f)]:.2f}" for f in F))

    # ------------------------------------------------------------ 1. tiers
    head("1. FEASIBILITY TIERS  (what kind of evidence does each case offer?)")
    emit("A: root has no logs | B: nothing flagged anywhere | C: root silent, OTHER services flagged (needs propagation)")
    emit("D: root flagged but others too (needs ranking) | E: root flagged alone (easy) | X: window too short")
    tt = pd.crosstab(cases["system"], cases["tier"])
    tt.loc["ALL"] = tt.sum()
    pct = (tt.div(tt.sum(axis=1), axis=0) * 100).round(1)
    emit("\ncounts:\n" + tt.to_string())
    emit("\n% of cases:\n" + pct.to_string())

    m_ = cases[cases.root_in_logs]
    emit("\nOwn-signal rate (root flagged) among cases where root HAS logs, by system x fault:")
    tab = m_.groupby(["system", "fault"]).agg(n=("case", "count"), root_flagged=("root_flag", "mean"),
                                            others_flagged=("n_other", "mean")).round(2)
    emit(tab.to_string())

    # ------------------------------------------------------------ 2. noise
    head("2. NOISE CHECK  (is a flag evidence, or just normal fluctuation?)")
    nf = feat.groupby(["system", "case"]).agg(naive_noisy=("nullflag_any", "sum"), real_flags=("flag_any", "sum"),
                                              n_svc=("service", "count")).reset_index()
    nf = nf.merge(cases[["case", "v_n1", "v_n2"]], on="case")
    nf = nf[nf.v_n1 & nf.v_n2]
    nf["expected_false"] = nf["n_svc"] * (1 - args.quantile ** len(F))
    t = nf.groupby("system").agg(cases=("case", "count"), services=("n_svc", "mean"),
                                 naive_noisy_no_fault=("naive_noisy", "mean"),
                                 expected_false_flags=("expected_false", "mean"),
                                 real_flags=("real_flags", "mean")).round(2)
    emit(t.to_string())
    emit("naive_noisy_no_fault : services that pass ONLY the absolute floors in a fault-free window (uncalibrated rule)")
    emit("expected_false_flags : approx. false flags/case after calibration (services x 3 features x (1-quantile))")
    emit("real_flags           : services flagged after the injection")
    emit("-> if real_flags is not clearly above expected_false_flags, flags are mostly noise.")

    # ------------------------------------------------------------ 3/4. methods
    heur = ["raw_err", "raw_vol", "raw_nov", "raw_combined", "adj_err", "adj_vol", "adj_nov",
            "adj_combined", "flag_guess", "flag_earliest"]
    base = ["random", "prior_rootset"]
    methods = base + heur
    if not args.no_ml:
        feat, learned = add_learned(feat, cases)
    else:
        learned = []
    methods += learned
    res = evaluate(feat, methods, cases)
    res = add_missing_cases(res, cases, methods)
    # oracle of heuristics (picks the best method per case using the label)
    orc = res[res.method.isin(heur)].groupby(["case", "system", "fault", "tier", "mode"], as_index=False)[
        ["p1", "p3", "mrr"]].max()
    orc["method"] = "oracle_best_of_heuristics"
    res = pd.concat([res, orc], ignore_index=True)
    order = methods + ["oracle_best_of_heuristics"]

    def table(sub, with_ci=False):
        t = sub.groupby("method").agg(n=("case", "nunique"), top1=("p1", "mean"), top3=("p3", "mean"),
                                      mrr=("mrr", "mean")).reindex([m for m in order if m in set(sub.method)])
        t["top1"] = (t.top1 * 100).round(1)
        t["top3"] = (t.top3 * 100).round(1)
        t["mrr"] = t.mrr.round(3)
        if with_ci:
            ci = {m: boot_ci(sub[sub.method == m]["p1"].values, args.boot) for m in t.index}
            t["top1_95CI"] = [f"[{100 * ci[m][0]:.0f},{100 * ci[m][1]:.0f}]" for m in t.index]
        return t.to_string()

    matched = res[res.case.isin(set(cases[cases.root_in_logs].case))]
    head("3. RANKING THE TRUE ROOT AMONG ALL SERVICES (matched cases only = root has logs)")
    emit("random = chance; prior_rootset = 'I know the 5 possible roots, pick one' (the REAL baseline);")
    emit("raw_* = no placebo; adj_* = placebo-adjusted; learned_* = ML on service-agnostic features")
    emit("(cv = grouped CV so repetitions never straddle train/test; loso = train on 2 systems, test on the 3rd)")
    for s, sub in matched[matched["mode"] == "all"].groupby("system"):
        emit(f"\n[{s}] cases={sub.case.nunique()}")
        emit(table(sub))
    emit("\n[ALL SYSTEMS, with bootstrap CI on Top-1]")
    emit(table(matched[matched["mode"] == "all"], with_ci=True))

    head("4. SAME, BUT RANKING ONLY AMONG THE ROOT-SET SERVICES (prior becomes the chance level)")
    for s, sub in matched[matched["mode"] == "rootset"].groupby("system"):
        emit(f"\n[{s}] cases={sub.case.nunique()}")
        emit(table(sub))

    head("5. WHERE DO THE METHODS WORK?  Top-1 / Top-3 by tier (all services, root has logs)")
    keep = [m for m in ["prior_rootset", "adj_combined", "flag_earliest", "learned_gb_loso",
                        "oracle_best_of_heuristics"] if m in set(res.method)]
    sub = matched[(matched["mode"] == "all") & matched.method.isin(keep)]
    t1 = sub.groupby(["tier", "method"])["p1"].mean().unstack().reindex(columns=keep) * 100
    t3 = sub.groupby(["tier", "method"])["p3"].mean().unstack().reindex(columns=keep) * 100
    n = sub.groupby("tier")["case"].nunique()
    emit("Top-1 %:\n" + t1.round(1).assign(n=n).to_string())
    emit("\nTop-3 %:\n" + t3.round(1).assign(n=n).to_string())

    # ------------------------------------------------------------ 6. ceilings
    head("6. HOW HIGH CAN LOGS-ONLY GO?  (Top-1 / Top-3 over ALL cases, unmatched counted as misses)")
    allc = res[res["mode"] == "all"]

    def cell(m, col="p1"):
        return allc[allc.method == m][col].mean() if m in set(allc.method) else np.nan

    def prop(mask):
        k, n_ = int(mask.sum()), len(mask)
        lo, hi = wilson(k, n_)
        return k / n_, lo, hi

    h = prop(cases["root_in_logs"])
    ev = prop(cases["root_in_logs"] & cases["root_flag"])
    an = prop(cases["root_in_logs"] & (cases["root_flag"] | (cases["n_other"] > 0)))
    rows = [
        ("A  hard ceiling: root has logs", h, "no method can use the root's own logs below this"),
        ("B  detectable: root flagged (conservative ref.)", ev, "methods can exceed it via sub-threshold signal"),
        ("C  any service flagged", an, "usable only with propagation/topology knowledge"),
    ]
    emit(f"{'level':46} {'Top-1 ceiling %':>16}  95% CI           note")
    for name, (p, lo, hi), note in rows:
        emit(f"{name:46} {100 * p:16.1f}  [{100 * lo:4.1f},{100 * hi:4.1f}]    {note}")
    emit("")
    emit(f"{'achieved (all cases)':46} {'Top-1 %':>8} {'Top-3 %':>8}")
    for m in order:
        if m in ("random",):
            continue
        emit(f"{m:46} {pc(cell(m)):>8} {pc(cell(m, 'p3')):>8}")

    # ------------------------------------------------------------ 7. verdict
    head("7. AUTO-GENERATED VERDICT (numbers above, not opinions)")
    prior1 = cell("prior_rootset")
    best_h = max(heur, key=lambda m: cell(m))
    best_l = max(learned, key=lambda m: cell(m)) if learned else None
    loso = [m for m in learned if m.endswith("loso")]
    best_loso = max(loso, key=lambda m: cell(m)) if loso else None
    ci_best = boot_ci(allc[allc.method == best_h]["p1"].values, args.boot)
    tier_share = cases["tier"].value_counts(normalize=True)
    strengths, weaknesses = [], []

    strengths.append(f"Root service has its own logs in {100 * h[0]:.0f}% of cases ({100 * (1 - h[0]):.0f}% have none).")
    if ev[0] >= 0.5:
        strengths.append(f"The root's own logs change beyond its normal noise in {100 * ev[0]:.0f}% of cases.")
    else:
        weaknesses.append(f"The root's own logs change clearly beyond normal noise in only {100 * ev[0]:.0f}% of cases "
                          f"-> in the other {100 * (1 - ev[0]):.0f}% the root's own logs give weak or no evidence.")
    for s in sorted(cases.system.unique()):
        cs = cases[cases.system == s]
        r = (cs.root_in_logs & cs.root_flag).mean()
        (strengths if r >= 0.7 else weaknesses).append(f"{s}: root flagged in {100 * r:.0f}% of cases.")
    cshare = tier_share.get("C_root_silent_others_flagged", 0)
    if cshare >= 0.1:
        weaknesses.append(f"{100 * cshare:.0f}% of cases: root silent but other services show symptoms "
                          f"-> only propagation reasoning (dependency knowledge) can solve them.")
    bshare = tier_share.get("B_silent_nothing_flagged", 0)
    if bshare >= 0.05:
        weaknesses.append(f"{100 * bshare:.0f}% of cases: nothing flagged anywhere -> the correct answer is 'logs insufficient'.")
    fp = nf["expected_false"].mean() if len(nf) else np.nan
    rl = nf["real_flags"].mean() if len(nf) else np.nan
    if len(nf):
        (weaknesses if rl < 2 * max(fp, 0.05) else strengths).append(
            f"Flags per case: {rl:.1f} after the fault vs ~{fp:.1f} expected by chance -> "
            f"{'signal is weak against noise' if rl < 2 * max(fp, 0.05) else 'flags are informative'}.")
    if ci_best[0] > prior1:
        strengths.append(f"Best heuristic ({best_h}) beats the prior: {100 * cell(best_h):.1f}% "
                         f"(CI {100 * ci_best[0]:.0f}-{100 * ci_best[1]:.0f}) vs prior {100 * prior1:.1f}%.")
    else:
        weaknesses.append(f"Best heuristic ({best_h}) = {100 * cell(best_h):.1f}% "
                          f"(CI {100 * ci_best[0]:.0f}-{100 * ci_best[1]:.0f}); prior = {100 * prior1:.1f}% "
                          f"-> not statistically better than guessing among the 5 possible roots.")
    if best_loso:
        gap = cell(best_loso) - prior1
        (strengths if gap > 0.05 else weaknesses).append(
            f"Learned ranker on unseen systems ({best_loso}): {100 * cell(best_loso):.1f}% "
            f"({100 * gap:+.1f} pts vs prior).")
    emit("STRENGTHS:")
    for x in strengths:
        emit("  + " + x)
    emit("WEAKNESSES:")
    for x in weaknesses:
        emit("  - " + x)

    orc1 = cell("oracle_best_of_heuristics")
    emit("\nMAXIMUM ACCURACY SUMMARY (Top-1, all cases):")
    emit(f"  chance among the 5 possible roots (prior)    : {100 * prior1:5.1f}%")
    emit(f"  best simple heuristic                        : {100 * cell(best_h):5.1f}%   ({best_h})")
    if best_loso:
        emit(f"  best learned, tested on an unseen system     : {100 * cell(best_loso):5.1f}%   ({best_loso})")
    if best_l:
        emit(f"  best learned, grouped CV (same systems)      : {100 * cell(best_l):5.1f}%   ({best_l})")
    emit(f"  root detectable at chosen sensitivity        : {100 * ev[0]:5.1f}%   (conservative reference)")
    emit(f"  oracle best-of-heuristics (optimistic)       : {100 * orc1:5.1f}%   (upper bound for these features)")
    emit(f"  hard ceiling (root has logs)                 : {100 * h[0]:5.1f}%   (absolute)")
    lo_ = cell(best_loso) if best_loso else cell(best_h)
    emit(f"  => realistic logs-only Top-1 range           : {100 * lo_:.0f}% - {100 * max(orc1, lo_):.0f}%")
    emit("     Going above it needs NEW information (service topology, traces, metrics), not better log statistics.")

    # ------------------------------------------------------------ save
    res.to_csv(f"{args.out}_results.csv", index=False)
    if not args.reuse:  # never overwrite the cache with a filtered / re-scored copy
        cases.to_csv(cpath, index=False)
        feat.to_csv(fpath, index=False)
    with open(f"{args.out}_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(REPORT))
    print(f"\nSaved: {args.out}_report.txt, {args.out}_results.csv, {fpath}, {cpath}")


if __name__ == "__main__":
    main()