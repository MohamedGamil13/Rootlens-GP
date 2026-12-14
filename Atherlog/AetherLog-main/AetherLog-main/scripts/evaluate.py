import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from configs.config_parser import load_config, parse_args


def _cls_metrics(y_true, y_pred):
    return {
        'accuracy': round(float(accuracy_score(y_true, y_pred)), 4),
        'macro_precision': round(float(precision_score(y_true, y_pred, average='macro', zero_division=0)), 4),
        'macro_recall': round(float(recall_score(y_true, y_pred, average='macro', zero_division=0)), 4),
        'macro_f1': round(float(f1_score(y_true, y_pred, average='macro', zero_division=0)), 4),
    }


def _ranking_metrics(gt_list, top3_list):
    top1, top3, mrr = [], [], []
    for gt, preds in zip(gt_list, top3_list):
        preds = list(preds or [])
        top1.append(1.0 if (preds and preds[0] == gt) else 0.0)
        top3.append(1.0 if gt in preds[:3] else 0.0)
        if gt in preds[:3]:
            mrr.append(1.0 / (preds[:3].index(gt) + 1))
        else:
            mrr.append(0.0)
    return {
        'top1_acc': round(float(np.mean(top1)), 4) if top1 else 0.0,
        'top3_acc': round(float(np.mean(top3)), 4) if top3 else 0.0,
        'mrr_at_3': round(float(np.mean(mrr)), 4) if mrr else 0.0,
    }


def evaluate_results(config):
    out_dir = os.path.abspath(os.path.join(BASE_DIR, config['output_dir']))
    results_path = os.path.join(out_dir, 'rca_results.jsonl')
    if not os.path.exists(results_path):
        raise FileNotFoundError(f'Missing {results_path}. Run rca_inference.py first.')

    with open(results_path, 'r', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]

    # Optional enrichment with feas_cases.csv log visibility tiers
    data_dir = os.path.abspath(os.path.join(BASE_DIR, config['dataset']['path']))
    feas_csv = os.path.join(data_dir, 'feas_cases.csv')
    tier_map = {}
    if os.path.exists(feas_csv):
        fdf = pd.read_csv(feas_csv)
        tier_map = dict(zip(fdf['case'], fdf['tier']))

    gt_svc = [r['gt_service'] for r in rows]
    pr_svc = [r['pred_service'] for r in rows]
    top3_svc = [r['top3_services'] for r in rows]

    gt_flt = [r['gt_fault_type'] for r in rows]
    pr_flt = [r['pred_fault_type'] for r in rows]
    top3_flt = [r['top3_fault_types'] for r in rows]

    gt_joint = [r['gt_joint'] for r in rows]
    pr_joint = [r['pred_joint'] for r in rows]

    latencies = [r['latency_s'] for r in rows]
    tot_tokens = sum(r['tokens']['total'] for r in rows)
    prompt_tokens = sum(r['tokens']['prompt'] for r in rows)
    output_tokens = sum(r['tokens']['output'] for r in rows)

    offline_stats = {}
    offline_path = os.path.join(out_dir, 'offline_kg_stats.json')
    if os.path.exists(offline_path):
        with open(offline_path, 'r', encoding='utf-8') as f:
            offline_stats = json.load(f)

    online_stats = {}
    online_path = os.path.join(out_dir, 'online_stats.json')
    if os.path.exists(online_path):
        with open(online_path, 'r', encoding='utf-8') as f:
            online_stats = json.load(f)

    by_system = {}
    for sys_name in sorted({r['system'] for r in rows}):
        sub = [r for r in rows if r['system'] == sys_name]
        by_system[sys_name] = {
            'n_cases': len(sub),
            'service': {
                **_cls_metrics([r['gt_service'] for r in sub], [r['pred_service'] for r in sub]),
                **_ranking_metrics([r['gt_service'] for r in sub], [r['top3_services'] for r in sub]),
            },
            'fault_type': {
                **_cls_metrics([r['gt_fault_type'] for r in sub], [r['pred_fault_type'] for r in sub]),
                **_ranking_metrics([r['gt_fault_type'] for r in sub], [r['top3_fault_types'] for r in sub]),
            },
            'joint': _cls_metrics([r['gt_joint'] for r in sub], [r['pred_joint'] for r in sub]),
            'avg_latency_s': round(float(np.mean([r['latency_s'] for r in sub])), 3),
        }

    by_tier = {}
    if tier_map:
        for r in rows:
            r['feas_tier'] = tier_map.get(r['case_id'], 'unknown')
        for tier in sorted({r['feas_tier'] for r in rows}):
            sub = [r for r in rows if r['feas_tier'] == tier]
            by_tier[tier] = {
                'n_cases': len(sub),
                'service_top1': round(float(np.mean([r['pred_service'] == r['gt_service'] for r in sub])), 4),
                'service_top3': round(float(np.mean([r['gt_service'] in r['top3_services'][:3] for r in sub])), 4),
                'fault_top1': round(float(np.mean([r['pred_fault_type'] == r['gt_fault_type'] for r in sub])), 4),
                'joint_acc': round(float(np.mean([r['pred_joint'] == r['gt_joint'] for r in sub])), 4),
            }

    metrics = {
        'n_test_cases': len(rows),
        'model': config['llm'].get('model'),
        'embedding': config['embedding'].get('method', 'tfidf'),
        'overall': {
            'service_localization': {
                **_cls_metrics(gt_svc, pr_svc),
                **_ranking_metrics(gt_svc, top3_svc),
            },
            'fault_type_classification': {
                **_cls_metrics(gt_flt, pr_flt),
                **_ranking_metrics(gt_flt, top3_flt),
            },
            'joint_service_and_fault': _cls_metrics(gt_joint, pr_joint),
        },
        'by_system': by_system,
        'by_feasibility_tier': by_tier,
        'latency_and_tokens': {
            'online_avg_case_latency_s': round(float(np.mean(latencies)), 3) if latencies else 0.0,
            'online_total_latency_s': round(float(np.sum(latencies)), 3),
            'online_prompt_tokens': prompt_tokens,
            'online_output_tokens': output_tokens,
            'online_total_tokens': tot_tokens,
            'online_avg_tokens_per_case': round(tot_tokens / len(rows), 1) if rows else 0.0,
            'offline_llm_usage': offline_stats.get('llm_usage', {}),
            'online_llm_usage_by_stage': online_stats.get('by_stage', {}),
        },
        'kg_summary': {
            'train_cases': offline_stats.get('train_cases'),
            'alignment': offline_stats.get('alignment'),
            'kg_nodes': offline_stats.get('kg_nodes'),
            'kg_edges': offline_stats.get('kg_edges'),
        },
    }

    eval_out = os.path.abspath(os.path.join(BASE_DIR, config['evaluation']['output_file']))
    with open(eval_out, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # Write human-readable Markdown report (tracked in git if desired!)
    report_path = os.path.abspath(os.path.join(BASE_DIR, config['evaluation'].get('report_file', 'outputs/pilot_report.md')))
    lines = [
        '# AetherLog Feasibility Pilot Report (RCAEval RE2)',
        '',
        f"- **Model:** `{metrics['model']}` | **Embeddings:** `{metrics['embedding']}` | **Test Cases:** `{metrics['n_test_cases']}`",
        f"- **Offline KG:** `{metrics['kg_summary'].get('train_cases')}` train cases -> "
        f"`{metrics['kg_summary'].get('kg_nodes')}` nodes, `{metrics['kg_summary'].get('kg_edges')}` edges",
        '',
        '## Overall Metrics',
        '',
        '| Task | Top-1 / Acc | Top-3 | MRR@3 | Macro-P | Macro-R | Macro-F1 |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    sv = metrics['overall']['service_localization']
    fl = metrics['overall']['fault_type_classification']
    jn = metrics['overall']['joint_service_and_fault']
    lines.append(
        f"| Root-Cause Service | {sv['top1_acc']*100:.1f}% | {sv['top3_acc']*100:.1f}% | {sv['mrr_at_3']:.3f} | "
        f"{sv['macro_precision']:.3f} | {sv['macro_recall']:.3f} | {sv['macro_f1']:.3f} |"
    )
    lines.append(
        f"| Fault Type | {fl['top1_acc']*100:.1f}% | {fl['top3_acc']*100:.1f}% | {fl['mrr_at_3']:.3f} | "
        f"{fl['macro_precision']:.3f} | {fl['macro_recall']:.3f} | {fl['macro_f1']:.3f} |"
    )
    lines.append(
        f"| Joint (Service + Fault) | {jn['accuracy']*100:.1f}% | — | — | "
        f"{jn['macro_precision']:.3f} | {jn['macro_recall']:.3f} | {jn['macro_f1']:.3f} |"
    )
    lines.extend([
        '',
        '## Breakdown by System',
        '',
        '| System | N | Service Top-1 | Service Top-3 | Fault Top-1 | Joint Acc | Avg Latency (s) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    for sys_name, sm in by_system.items():
        lines.append(
            f"| {sys_name} | {sm['n_cases']} | {sm['service']['top1_acc']*100:.1f}% | "
            f"{sm['service']['top3_acc']*100:.1f}% | {sm['fault_type']['top1_acc']*100:.1f}% | "
            f"{sm['joint']['accuracy']*100:.1f}% | {sm['avg_latency_s']:.2f} |"
        )
    if by_tier:
        lines.extend([
            '',
            '## Breakdown by Log Feasibility Tier (`feas_cases.csv`)',
            '',
            '| Tier | N | Service Top-1 | Service Top-3 | Fault Top-1 | Joint Acc |',
            '| :--- | :---: | :---: | :---: | :---: | :---: |',
        ])
        for tier, tm in by_tier.items():
            lines.append(
                f"| {tier} | {tm['n_cases']} | {tm['service_top1']*100:.1f}% | "
                f"{tm['service_top3']*100:.1f}% | {tm['fault_top1']*100:.1f}% | {tm['joint_acc']*100:.1f}% |"
            )

    lt = metrics['latency_and_tokens']
    off_u = lt.get('offline_llm_usage', {})
    lines.extend([
        '',
        '## Latency & Token Usage',
        '',
        f"- **Offline KG Construction:** {off_u.get('calls', 0)} calls, {off_u.get('total_tokens', 0)} total tokens "
        f"(prompt={off_u.get('prompt_tokens', 0)}, output={off_u.get('output_tokens', 0)}), {off_u.get('total_latency_s', 0)}s total",
        f"- **Online Inference:** {len(rows)*3} calls ({lt['online_avg_case_latency_s']:.2f}s/case avg, {lt['online_total_latency_s']:.2f}s total)",
        f"- **Online Tokens:** {lt['online_total_tokens']} total ({lt['online_avg_tokens_per_case']:.1f} tokens/case avg; "
        f"prompt={lt['online_prompt_tokens']}, output={lt['online_output_tokens']})",
        '',
        '## Per-Case Predictions',
        '',
        '| Case | Tier | GT Service | Pred Service (Top-3) | GT Fault | Pred Fault | Tokens | Latency (s) |',
        '| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |',
    ])
    for r in rows:
        svc_ok = 'OK' if r['pred_service'] == r['gt_service'] else ('TOP3' if r['gt_service'] in r['top3_services'][:3] else 'MISS')
        flt_ok = 'OK' if r['pred_fault_type'] == r['gt_fault_type'] else 'MISS'
        lines.append(
            f"| {r['case_id']} | {r.get('feas_tier', '-')} | {r['gt_service']} | "
            f"{r['pred_service']} [{svc_ok}] ({', '.join(r['top3_services'])}) | "
            f"{r['gt_fault_type']} | {r['pred_fault_type']} [{flt_ok}] | "
            f"{r['tokens']['total']} | {r['latency_s']:.2f} |"
        )

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(json.dumps(metrics, indent=2))
    print(f'\nSaved metrics to {eval_out} and report to {report_path}')
    return metrics


def main():
    args = parse_args()
    config = load_config(args.config)
    evaluate_results(config)


if __name__ == '__main__':
    main()
