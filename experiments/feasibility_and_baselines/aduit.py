import os
import re
import sys
import json
import warnings
import pandas as pd


warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")


ERR = re.compile(
    r"\b(?:error|exception|fail|failed|failure|timeout|timed out|refused|denied|unavailable|panic|fatal|crash|oom|killed|abort|throttled)\b",
    re.I,
)
CHANGE = re.compile(
    r"\b(?:config|deploy|rollout|restart|scale|reload|upgrade|migrate|version|replica)\b",
    re.I,
)
LEAK = re.compile(
    r"\b(?:chaos|stress|stress-ng|netem|inject|injected|injection|fault)\b",
    re.I,
)

def mask(msg):
    s = str(msg)
  
    s = re.sub(r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?", "<TIME>", s)
  
    s = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<UUID>", s, flags=re.I)
    s = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<IP>", s)
    s = re.sub(r"\b[0-9a-f]{16,}\b", "<HEX>", s, flags=re.I)
    s = re.sub(r"0x[0-9a-f]+|\b\d+(?:\.\d+)?\b", "<*>", s, flags=re.I)
    return s

def group_stack_traces(df, ts="t", svc="container_name", msg="message"):
    df = df.sort_values([svc, ts]).reset_index(drop=True)
    is_cont = df[msg].astype(str).str.match(r"^(?:\s+at\s+|\t|Caused by:|Suppressed:|\.\.\.\s+\d+\s+more)")
    same_svc = df[svc] == df[svc].shift(1)
    close_time = (df[ts] - df[ts].shift(1)).abs() <= 2
    df["grp_id"] = (~(is_cont & same_svc & close_time)).cumsum()

    grouped = df.groupby("grp_id", as_index=False).agg({
        ts: "first",
        svc: "first",
        msg: lambda x: "\n".join(x.astype(str))
    })
    return grouped.drop(columns=["grp_id"])

def changed(base, fault, base_min, fault_min, msg):
    new_tpls = sorted(set(fault["tpl"]) - set(base["tpl"]))
    err_b = base[msg].astype(str).str.contains(ERR).sum() / base_min
    err_f = fault[msg].astype(str).str.contains(ERR).sum() / fault_min
    chg_f = fault[msg].astype(str).str.contains(CHANGE).sum()
    rate = (len(fault) / fault_min) / max(len(base) / base_min, 1e-9)

    visible = (
        len(new_tpls) >= 2
        or err_f >= 3 * max(err_b, 0.1)
        or rate >= 3
        or rate <= 1 / 3
        or chg_f >= 2
    )
    return {
        "visible": bool(visible),
        "new_tpls": new_tpls,
        "err_before": round(float(err_b), 2),
        "err_after": round(float(err_f), 2),
        "change_hits": int(chg_f),
        "rate_ratio": round(float(rate), 2),
    }

def audit_traces(folder, log_services, sample_messages):
    trace_path = os.path.join(folder, "traces.parquet")
    if not os.path.exists(trace_path):
        return {"has_traces": False}

    tdf = pd.read_parquet(trace_path)
    cols = set(tdf.columns)
    has_parent = "parentSpanID" in cols or "parent_span_id" in cols
    svc_col = "serviceName" if "serviceName" in cols else ("service" if "service" in cols else None)
    tid_col = "traceID" if "traceID" in cols else ("trace_id" if "trace_id" in cols else None)

    trace_svcs = set(tdf[svc_col].dropna().unique()) if svc_col else set()
    overlap = sorted(log_services & trace_svcs)
    only_in_logs = sorted(log_services - trace_svcs)

    tid_in_logs = False
    if tid_col and len(tdf) > 0:
        sample_tids = [str(x) for x in tdf[tid_col].dropna().unique()[:50] if len(str(x)) > 6]
        joined_logs = " ".join(sample_messages[:2000])
        tid_in_logs = any(tid in joined_logs for tid in sample_tids)

    return {
        "has_traces": True,
        "n_spans": int(len(tdf)),
        "has_parent_span": has_parent,
        "service_name_overlap_count": len(overlap),
        "services_only_in_logs": only_in_logs[:5],
        "trace_id_found_in_logs": tid_in_logs,
    }

def audit_case(folder, root_service, fault_type):
    log_path = os.path.join(folder, "logs.parquet")
    inj_path = os.path.join(folder, "inject_time.txt")
    df = pd.read_parquet(log_path)
    inject_time = int(float(open(inj_path).read().strip()))

    r = {"case": os.path.basename(folder), "root_service": root_service, "fault": fault_type}
    t = pd.to_numeric(df["timestamp"], errors="coerce")
    r["parse_rate"] = round(float(t.notna().mean()), 4)
    df = df.loc[t.notna()].copy()
    scale = 1000.0 if t[t.notna()].median() > 1e12 else 1.0
    df["t"] = t[t.notna()] / scale
    r["unit"] = "ms" if scale == 1000.0 else "s"
    gaps = df["t"].drop_duplicates().sort_values().diff().dropna()
    r["resolution_s"] = 1.0 if (df["t"] % 1 == 0).all() else float(gaps[gaps > 0].min())
    r["minutes_before_inject"] = round((inject_time - df["t"].min()) / 60, 1)
    r["minutes_after_inject"] = round((df["t"].max() - inject_time) / 60, 1)

    raw_lines = len(df)
    df = group_stack_traces(df, ts="t")
    r["raw_lines"] = raw_lines
    r["grouped_events"] = len(df)

    all_svcs = set(df["container_name"].dropna().unique())
    r["n_services"] = len(all_svcs)
    r["root_service_exact_match"] = root_service in all_svcs

    first_lines = df["message"].astype(str).str.split("\n").str[0]
    df["tpl"] = first_lines.map(mask)
    total_tpls = df["tpl"].nunique()
    cutoff_90 = int(len(df) * 0.9)
    seen_before_90 = set(df.iloc[:cutoff_90]["tpl"])
    new_in_last_10 = set(df.iloc[cutoff_90:]["tpl"]) - seen_before_90
    r["total_templates"] = int(total_tpls)
    r["template_drift_pct"] = round(len(new_in_last_10) / max(total_tpls, 1) * 100, 1)

    base_min = max(inject_time - df["t"].min(), 60) / 60
    fault_min = max(df["t"].max() - inject_time, 60) / 60
    base, fault = df[df["t"] < inject_time], df[df["t"] >= inject_time]

    vis = {}
    for name, g in df.groupby("container_name"):
        b, f = g[g["t"] < inject_time], g[g["t"] >= inject_time]
        vis[name] = changed(b, f, base_min, fault_min, "message")

    r["services_changed"] = sorted(k for k, v in vis.items() if v["visible"])
    if root_service in vis:
        rv = vis[root_service]
        r["root_visible"] = rv["visible"]
        r["root_err_before_after"] = [rv["err_before"], rv["err_after"]]
        r["root_change_hits"] = rv["change_hits"]
        r["root_rate_ratio"] = rv["rate_ratio"]
        r["root_new_templates_sample"] = rv["new_tpls"][:3]
    else:
        r["root_visible"] = False

    g = fault[fault["container_name"] == root_service]
    known = set(base[base["container_name"] == root_service]["tpl"])
    hit = g[(~g["tpl"].isin(known)) | g["message"].astype(str).str.contains(ERR) | g["message"].astype(str).str.contains(CHANGE)]
    r["lag_first_anomaly_s"] = round(float(hit["t"].min() - inject_time), 1) if len(hit) else None

    leak_mask = df["message"].astype(str).str.contains(LEAK)
    leak_msgs = df.loc[leak_mask, "message"].astype(str)
    real_leaks = [m for m in leak_msgs if "DependencyInjection" not in m and "Autowired" not in m]
    r["real_leak_hits"] = len(real_leaks)
    r["leak_examples"] = real_leaks[:3]

    r["traces_audit"] = audit_traces(folder, all_svcs, df["message"].astype(str).tolist())
    fault_root_tpls = set(fault[fault["container_name"] == root_service]["tpl"])
    return r, fault_root_tpls

def run_full_audit(base_dir="."):
    folders = sorted([
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d)) and re.match(r"^re[123](ob|ss|tt)_", d)
    ])

    if not folders:
        print("No case folders found!")
        return

    all_results = []
    pair_tpls = {}

    print(f"Auditing {len(folders)} cases...\n")
    for f_name in folders:
        parts = f_name.split("_")
        if len(parts) < 4:
            continue
        sys_code, svc, fault, rep = parts[0], parts[1], parts[2], parts[3]
        folder_path = os.path.join(base_dir, f_name)
        if not os.path.exists(os.path.join(folder_path, "logs.parquet")):
            continue

        res, f_tpls = audit_case(folder_path, svc, fault)
        res["system"] = sys_code
        all_results.append(res)
        pair_tpls.setdefault((sys_code, svc, fault), {})[rep] = f_tpls

        print(
            f"{f_name:38} | Vis: {str(res['root_visible']):5} | "
            f"Err: {str(res.get('root_err_before_after', '-')):11} | "
            f"Lag: {str(res['lag_first_anomaly_s']):6}s | "
            f"Drift: {res['template_drift_pct']:4}% | Leaks: {res['real_leak_hits']}"
        )

    df_res = pd.DataFrame(all_results)

    print("\n" + "="*80)
    print("1. LOG-VISIBILITY CEILING PER SYSTEM & FAULT (Check C3):")
    for (sys_code, fault), grp in df_res.groupby(["system", "fault"]):
        vis_pct = grp["root_visible"].mean() * 100
        med_lag = grp["lag_first_anomaly_s"].dropna().median()
        status = "VISIBLE" if vis_pct >= 30 else "LOG-INVISIBLE"
        print(f"  - [{sys_code}] Fault [{fault:6}]: {vis_pct:5.1f}% ({grp['root_visible'].sum()}/{len(grp)}) | Med Lag: {str(med_lag):5}s | {status}")

    print("\n" + "="*80)
    print("2. REPETITION JACCARD SIMILARITY (Check C6):")
    for (sys_code, svc, fault), reps in pair_tpls.items():
        if len(reps) >= 2:
            keys = sorted(reps.keys())
            sims = []
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    s1, s2 = reps[keys[i]], reps[keys[j]]
                    jac = len(s1 & s2) / max(len(s1 | s2), 1)
                    sims.append(round(jac, 2))
            avg_sim = sum(sims) / len(sims)
            note = "NEAR-COPIES (Protocol A = upper bound)" if avg_sim >= 0.9 else "DIVERSE"
            print(f"  - [{sys_code}] ({svc}, {fault}): {sims} -> Avg = {avg_sim:.2f} | {note}")

    print("\n" + "="*80)
    print("3. TRACES AUDIT SAMPLE (Check C8):")
    for sys_code, grp in df_res.groupby("system"):
        print(f"  - [{sys_code}]: {json.dumps(grp.iloc[0]['traces_audit'])}")

    with open("audit_report.json", "w", encoding="utf-8") as out:
        json.dump(all_results, out, indent=2, ensure_ascii=False)
    print("\nFull report saved to: audit_report.json")

if __name__ == "__main__":
    run_full_audit(".")

