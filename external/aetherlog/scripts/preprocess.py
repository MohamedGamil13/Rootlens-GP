import argparse
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from configs.config_parser import load_config

CASE_RE = re.compile(r'^(re2(?:ob|ss|tt))_(.+?)_(cpu|delay|disk|loss|mem|socket)_(\d+)$')
ERR_RE = re.compile(
    r'\b(?:error|exception|fail|failed|failure|timeout|timed out|refused|denied|'
    r'unavailable|panic|fatal|crash|oom|killed|abort|throttled|warn|warning)\b'
    r'|(?:HTTP/1\.[01]"\s+|status[=:\s]+)[45]\d{2}\b',
    re.I,
)
CONT_RE = re.compile(r'^(?:\s+at\s+|\t|Caused by:|Suppressed:|\.\.\.\s+\d+\s+more)')
MASK_RE = re.compile(
    r'eyJ[A-Za-z0-9_.-]+'
    r'|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?'
    r'|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
    r'|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b'
    r'|\b[0-9a-f]{16,}\b'
    r'|\b(?=[A-Z0-9]{8,}\b)(?=.*[A-Z])(?=.*\d)[A-Z0-9]+\b'
    r'|0x[0-9a-f]+'
    r'|\b\d+(?:\.\d+)?\b',
    re.I,
)


def mask_message(msg: str) -> str:
    return MASK_RE.sub('<*>', msg)


def discover_cases(data_dir: str, systems=None):
    cases = []
    for name in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, name)
        m = CASE_RE.match(name)
        if not (m and os.path.isdir(folder)):
            continue
        system, root_service, fault_type, rep = m.groups()
        if systems and system not in systems:
            continue
        logs_path = os.path.join(folder, 'logs.parquet')
        inject_path = os.path.join(folder, 'inject_time.txt')
        if not (os.path.exists(logs_path) and os.path.exists(inject_path)):
            continue
        cases.append({
            'case_id': name,
            'folder': folder,
            'system': system,
            'root_service': root_service,
            'fault_type': fault_type,
            'rep': int(rep),
        })
    return cases


def select_stratified_split(cases, train_per_system=6, test_per_system=5, seed=42):
    """
    Create strictly disjoint train (offline KG) and pilot test sets.
    - Train: prefers rep==1, picking 1 case per fault_type per system (6 fault types x 3 systems = 18,
      i.e. 3 representative cases per fault_type as in AetherLog paper).
    - Test: prefers rep>=2, stratified across fault_types and services per system.
    """
    rng = np.random.default_rng(seed)
    by_sys = {}
    for c in cases:
        by_sys.setdefault(c['system'], []).append(c)

    train_set, test_set = [], []
    for sys_name, sys_cases in sorted(by_sys.items()):
        faults = sorted({c['fault_type'] for c in sys_cases})
        sys_train = []
        used_svcs_train = set()

        # Offline KG: pick 1 rep==1 case per fault type, diversifying services
        for flt in faults:
            cands = [c for c in sys_cases if c['fault_type'] == flt and c['rep'] == 1]
            if not cands:
                cands = [c for c in sys_cases if c['fault_type'] == flt]
            fresh = [c for c in cands if c['root_service'] not in used_svcs_train]
            pool = fresh if fresh else cands
            chosen = pool[int(rng.integers(0, len(pool)))]
            sys_train.append(chosen)
            used_svcs_train.add(chosen['root_service'])
            if len(sys_train) >= train_per_system:
                break

        train_ids = {c['case_id'] for c in sys_train}

        # Pilot Test: strictly disjoint from train, prefer rep in (2, 3), cover services & faults
        test_pool = [c for c in sys_cases if c['case_id'] not in train_ids and c['rep'] >= 2]
        if len(test_pool) < test_per_system:
            test_pool = [c for c in sys_cases if c['case_id'] not in train_ids]

        sys_test = []
        used_svcs_test = set()
        used_faults_test = set()
        # Sort deterministically then pick diverse (fault_type, service) pairs
        rng.shuffle(test_pool)
        for _ in range(test_per_system):
            best = None
            best_score = -1
            for c in test_pool:
                if c['case_id'] in {x['case_id'] for x in sys_test}:
                    continue
                score = (2 if c['root_service'] not in used_svcs_test else 0) + (
                    2 if c['fault_type'] not in used_faults_test else 0
                )
                if score > best_score:
                    best_score = score
                    best = c
            if best is None:
                break
            sys_test.append(best)
            used_svcs_test.add(best['root_service'])
            used_faults_test.add(best['fault_type'])

        train_set.extend(sys_train)
        test_set.extend(sys_test)

    return train_set, test_set


def build_log_digest(case_meta: dict, max_log_lines: int = 35, max_chars: int = 3500) -> dict:
    """
    Compress a raw RCAEval logs.parquet case (80k-270k rows) into an unsupervised,
    leak-free causal log digest suitable for LLM summarization and entity extraction.
    """
    folder = case_meta['folder']
    df = pd.read_parquet(
        os.path.join(folder, 'logs.parquet'),
        columns=['timestamp', 'container_name', 'message'],
    )
    with open(os.path.join(folder, 'inject_time.txt'), 'r', encoding='utf-8') as f:
        inject_time = float(f.read().strip())

    t = pd.to_numeric(df['timestamp'], errors='coerce')
    ok = t.notna()
    df = df.loc[ok].copy()
    t = t[ok]
    if len(t) == 0:
        raise ValueError(f"No valid timestamps in {case_meta['case_id']}")
    if float(t.median()) > 1e12:
        t = t / 1000.0

    d = pd.DataFrame({
        't': t.values.astype(float),
        'svc': df['container_name'].astype(str).values,
        'msg': df['message'].astype(str).values,
    })

    # Drop stack-trace continuation lines to avoid blowing up token limits
    is_cont = d['msg'].str.match(CONT_RE)
    d = d.loc[~is_cont].reset_index(drop=True)

    first_line = d['msg'].str.split('\n').str[0].str.slice(0, 260)
    uniq = pd.unique(first_line)
    err_map = {u: bool(ERR_RE.search(u)) for u in uniq}
    tpl_map = {u: mask_message(u) for u in uniq}
    d['first'] = first_line
    d['is_err'] = first_line.map(err_map).values
    d['tpl'] = first_line.map(tpl_map).values

    tmin, tmax = float(d['t'].min()), float(d['t'].max())
    pre_min = max(inject_time - tmin, 60.0) / 60.0
    post_min = max(tmax - inject_time, 60.0) / 60.0

    all_services = sorted(d['svc'].unique().tolist())
    svc_stats = []
    candidate_events = []

    for svc, g in d.groupby('svc', sort=False):
        g = g.sort_values('t', kind='stable')
        pre_g = g[g['t'] < inject_time]
        post_g = g[g['t'] >= inject_time]

        pre_tpls = set(pre_g['tpl'].tolist())
        post_is_new = ~post_g['tpl'].isin(pre_tpls)
        new_tpl_count = int(post_g.loc[post_is_new, 'tpl'].nunique())

        pre_rate = len(pre_g) / pre_min
        post_rate = len(post_g) / post_min
        vol_log2 = abs(math.log2((post_rate + 0.1) / (pre_rate + 0.1)))

        pre_err_rate = float(pre_g['is_err'].sum()) / pre_min
        post_err_rate = float(post_g['is_err'].sum()) / post_min
        err_delta = max(post_err_rate - pre_err_rate, 0.0)

        anom_mask = post_g['is_err'].values | post_is_new.values
        if anom_mask.any():
            first_anom_lag = float(post_g.loc[anom_mask, 't'].iloc[0] - inject_time)
        else:
            first_anom_lag = None

        anomaly_score = err_delta * 2.0 + new_tpl_count * 0.5 + vol_log2 * 1.5
        svc_stats.append({
            'service': svc,
            'pre_rate': round(pre_rate, 1),
            'post_rate': round(post_rate, 1),
            'vol_ratio': round((post_rate + 0.1) / (pre_rate + 0.1), 2),
            'pre_err_pm': round(pre_err_rate, 2),
            'post_err_pm': round(post_err_rate, 2),
            'new_templates': new_tpl_count,
            'first_anom_lag_s': round(first_anom_lag, 1) if first_anom_lag is not None else None,
            'score': round(anomaly_score, 2),
        })

        # Collect representative post-injection templates per service
        post_work = post_g.copy()
        post_work['is_new'] = post_is_new.values
        for tpl, tg in post_work.groupby('tpl', sort=False):
            is_new = bool(tg['is_new'].iloc[0])
            is_err = bool(tg['is_err'].iloc[0])
            count = len(tg)
            first_t = float(tg['t'].iloc[0] - inject_time)
            sample_msg = str(tg['first'].iloc[0])
            priority = (3 if (is_new and is_err) else 2 if is_err else 1 if is_new else 0)
            candidate_events.append({
                'priority': priority,
                'count': count,
                'lag_s': round(first_t, 1),
                'svc': svc,
                'is_new': is_new,
                'is_err': is_err,
                'msg': sample_msg,
            })

    svc_stats.sort(key=lambda x: (-x['score'], x['service']))

    # Prioritize error & novel messages first, then chronological earliest; cap per-service noise
    candidate_events.sort(key=lambda x: (-x['priority'], -x['count'], x['lag_s']))
    selected_events = []
    per_svc_cap = {}
    per_svc_new_cap = {}
    for ev in candidate_events:
        if ev['priority'] == 0 and len(selected_events) >= 12:
            continue
        cnt = per_svc_cap.get(ev['svc'], 0)
        if cnt >= 5:
            continue
        if not ev['is_err']:
            ncnt = per_svc_new_cap.get(ev['svc'], 0)
            if ncnt >= 2:
                continue
            per_svc_new_cap[ev['svc']] = ncnt + 1
        selected_events.append(ev)
        per_svc_cap[ev['svc']] = cnt + 1
        if len(selected_events) >= max_log_lines:
            break
    selected_events.sort(key=lambda x: x['lag_s'])

    lines = [
        f"System: {case_meta['system']} | Total Log Lines: {len(d)} | Pre-window: {pre_min:.1f}m | Post-window: {post_min:.1f}m",
        f"Observed Services ({len(all_services)}): {', '.join(all_services)}",
        "",
        "Per-Service Post-vs-Pre Log Signals (top anomalous first):",
    ]
    for st in svc_stats[:12]:
        lag_str = f"+{st['first_anom_lag_s']}s" if st['first_anom_lag_s'] is not None else "none"
        lines.append(
            f"- {st['service']}: rate {st['pre_rate']}->{st['post_rate']}/min (x{st['vol_ratio']}), "
            f"err {st['pre_err_pm']}->{st['post_err_pm']}/min, new_tpl={st['new_templates']}, first_anom={lag_str}"
        )

    lines.append("")
    lines.append("Representative Post-Injection Log Events:")
    for ev in selected_events:
        tags = []
        if ev['is_new']:
            tags.append("NEW")
        if ev['is_err']:
            tags.append("ERR")
        tag_str = f"[{'/'.join(tags)}]" if tags else "[INFO]"
        lines.append(f"[+{ev['lag_s']}s] [{ev['svc']}] {tag_str} (x{ev['count']}) {ev['msg']}")

    digest = "\n".join(lines)
    if len(digest) > max_chars:
        digest = digest[:max_chars - 20] + "\n...[truncated]"

    return {
        'case_id': case_meta['case_id'],
        'system': case_meta['system'],
        'root_service': case_meta['root_service'],
        'fault_type': case_meta['fault_type'],
        'rep': case_meta['rep'],
        'candidate_services': all_services,
        'n_raw_lines': int(len(df)),
        'log_digest': digest,
    }


def preprocess_rcaeval(config_path: str):
    config = load_config(config_path)
    ds_cfg = config['dataset']
    data_dir = os.path.abspath(os.path.join(BASE_DIR, ds_cfg['path']))
    out_dir = os.path.abspath(os.path.join(BASE_DIR, config['output_dir']))
    os.makedirs(out_dir, exist_ok=True)

    systems = ds_cfg.get('systems', ['re2ob', 're2ss', 're2tt'])
    cases = discover_cases(data_dir, systems=systems)
    if not cases:
        raise RuntimeError(f"No RCAEval cases found in {data_dir}")

    train_per_sys = ds_cfg.get('train_cases_per_system', 6)
    test_per_sys = ds_cfg.get('pilot_test_cases_per_system', 5)
    seed = config.get('random_seed', 42)
    max_lines = ds_cfg.get('max_digest_lines', 35)
    max_chars = ds_cfg.get('max_digest_chars', 3500)

    train_meta, test_meta = select_stratified_split(
        cases, train_per_system=train_per_sys, test_per_system=test_per_sys, seed=seed
    )

    print(f"Discovered {len(cases)} valid cases across {systems}.")
    print(f"Selected {len(train_meta)} offline KG train cases and {len(test_meta)} held-out pilot test cases.")

    train_records = []
    for meta in tqdm(train_meta, desc="Preprocessing train cases"):
        train_records.append(build_log_digest(meta, max_log_lines=max_lines, max_chars=max_chars))

    test_records = []
    for meta in tqdm(test_meta, desc="Preprocessing pilot test cases"):
        test_records.append(build_log_digest(meta, max_log_lines=max_lines, max_chars=max_chars))

    train_path = os.path.join(out_dir, 'train_logs.jsonl')
    test_path = os.path.join(out_dir, 'test_logs.jsonl')
    with open(train_path, 'w', encoding='utf-8') as f:
        for r in train_records:
            f.write(json.dumps(r) + '\n')
    with open(test_path, 'w', encoding='utf-8') as f:
        for r in test_records:
            f.write(json.dumps(r) + '\n')

    print(f"Saved train_logs.jsonl ({len(train_records)}) and test_logs.jsonl ({len(test_records)}) to {out_dir}")
    return train_records, test_records


def main():
    parser = argparse.ArgumentParser(description='Preprocess RCAEval RE2 logs for AetherLog')
    parser.add_argument('--config', default=os.path.join(BASE_DIR, 'configs', 'config.yaml'))
    args = parser.parse_args()
    preprocess_rcaeval(args.config)


if __name__ == '__main__':
    main()
