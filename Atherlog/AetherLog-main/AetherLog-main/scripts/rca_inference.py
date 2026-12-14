import argparse
import json
import logging
import os
import sys
import time

from tqdm import tqdm

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from configs.config_parser import load_config, merge_args_with_config, parse_args
from models.prompt_templates.rca_prompt import (
    LOG_SUMMARY_PROMPT,
    ONLINE_ENTITY_EXTRACT_PROMPT,
    RCA_COT_PROMPT,
)
from scripts.evaluate import evaluate_results
from scripts.recall_entities import KGEntityRetriever
from utils.llm_client import GeminiClient

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('AetherLog')


def _extract_service_signal_block(log_digest: str) -> str:
    marker = 'Per-Service Post-vs-Pre Log Signals (top anomalous first):'
    end_marker = 'Representative Post-Injection Log Events:'
    if marker in log_digest and end_marker in log_digest:
        block = log_digest.split(marker, 1)[1].split(end_marker, 1)[0].strip()
        return block
    return '\n'.join(log_digest.splitlines()[:15])


def _format_kg_context(recalled: list) -> str:
    if not recalled:
        return 'No matching KG entities found.'
    lines = []
    for i, item in enumerate(recalled, 1):
        triples_str = '; '.join(item['kg_triples']) if item['kg_triples'] else 'none'
        lines.append(
            f"{i}. Entity: \"{item['kg_entity']}\" | Similarity: {item['similarity']:.4f} "
            f"(matched \"{item['matched_query_entity']}\")\n"
            f"   Associated Fault Types: {item['associated_fault_types']}\n"
            f"   KG Relations: {triples_str}"
        )
    return '\n'.join(lines)


def _normalize_choice(pred: str, candidates: list) -> str:
    if not pred:
        return candidates[0] if candidates else ''
    p = str(pred).strip()
    if p in candidates:
        return p
    low_map = {c.lower(): c for c in candidates}
    if p.lower() in low_map:
        return low_map[p.lower()]
    for c in candidates:
        if c.lower() in p.lower() or p.lower() in c.lower():
            return c
    return p


def _normalize_top3(items, primary: str, candidates: list) -> list:
    out = []
    if primary:
        out.append(primary)
    for x in (items or []):
        nx = _normalize_choice(x, candidates)
        if nx in candidates and nx not in out:
            out.append(nx)
    for c in candidates:
        if len(out) >= 3:
            break
        if c not in out:
            out.append(c)
    return out[:3]


def run_rca_inference(config):
    out_dir = os.path.abspath(os.path.join(BASE_DIR, config['output_dir']))
    test_file = os.path.join(out_dir, 'test_logs.jsonl')
    if not os.path.exists(test_file):
        raise FileNotFoundError(f'Missing {test_file}. Run preprocess.py first.')

    with open(test_file, 'r', encoding='utf-8') as f:
        test_cases = [json.loads(line) for line in f]

    emb_path = os.path.abspath(os.path.join(BASE_DIR, config['embedding']['save_path']))
    vec_path = os.path.abspath(os.path.join(BASE_DIR, config['knowledge_graph']['entity_vectors_file']))
    kg_path = os.path.abspath(os.path.join(BASE_DIR, config['knowledge_graph']['kg_json_file']))
    retriever = KGEntityRetriever(emb_path, vec_path, kg_path)

    llm = GeminiClient(config['llm'])
    top_k = int(config.get('entity_recall', {}).get('top_k', 3))
    fault_types = config['dataset'].get('fault_types', ['cpu', 'delay', 'disk', 'loss', 'mem', 'socket'])

    rca_results = []
    recall_logs = []

    for case in tqdm(test_cases, desc='Online AetherLog RCA'):
        t_case_start = time.perf_counter()

        # Step 1: Log Summary Generation
        sum_prompt = LOG_SUMMARY_PROMPT.format(log_digest=case['log_digest'])
        sum_resp, u_sum = llm.generate(sum_prompt, expect_json=True, stage='online_summary')
        summary_text = str(sum_resp.get('summary', '')).strip()

        # Step 2: Entity Extraction from Summary + Top-K KG Recall
        ent_prompt = ONLINE_ENTITY_EXTRACT_PROMPT.format(summary=summary_text)
        ent_resp, u_ent = llm.generate(ent_prompt, expect_json=True, stage='online_entity_extract')
        query_entities = [str(e).strip() for e in ent_resp.get('entities', []) if str(e).strip()]

        t_ret0 = time.perf_counter()
        recalled = retriever.recall(query_entities, top_k=top_k)
        ret_latency = time.perf_counter() - t_ret0

        recall_logs.append({
            'case_id': case['case_id'],
            'query_entities': query_entities,
            'recalled': recalled,
            'retrieval_latency_s': round(ret_latency, 5),
        })

        # Step 3: CoT RCA via LLM Prompting
        svc_signals = _extract_service_signal_block(case['log_digest'])
        kg_context = _format_kg_context(recalled)
        rca_prompt = RCA_COT_PROMPT.format(
            system=case['system'],
            candidate_services=', '.join(case['candidate_services']),
            candidate_fault_types=', '.join(fault_types),
            summary=summary_text,
            service_signals=svc_signals,
            top_k=top_k,
            kg_context=kg_context,
        )
        rca_resp, u_rca = llm.generate(rca_prompt, expect_json=True, stage='online_rca')
        case_latency = time.perf_counter() - t_case_start

        pred_svc = _normalize_choice(rca_resp.get('predicted_service', ''), case['candidate_services'])
        top3_svcs = _normalize_top3(rca_resp.get('top3_services', []), pred_svc, case['candidate_services'])
        pred_flt = _normalize_choice(rca_resp.get('predicted_fault_type', ''), fault_types)
        top3_flts = _normalize_top3(rca_resp.get('top3_fault_types', []), pred_flt, fault_types)

        case_tokens = u_sum['total_tokens'] + u_ent['total_tokens'] + u_rca['total_tokens']
        rca_results.append({
            'case_id': case['case_id'],
            'system': case['system'],
            'gt_service': case['root_service'],
            'gt_fault_type': case['fault_type'],
            'gt_joint': f"{case['root_service']}::{case['fault_type']}",
            'pred_service': pred_svc,
            'top3_services': top3_svcs,
            'pred_fault_type': pred_flt,
            'top3_fault_types': top3_flts,
            'pred_joint': f'{pred_svc}::{pred_flt}',
            'summary': summary_text,
            'query_entities': query_entities,
            'recalled_kg_entities': recalled,
            'reasoning': rca_resp.get('reasoning', ''),
            'knowledge_triples': rca_resp.get('knowledge_triples', []),
            'latency_s': round(case_latency, 4),
            'tokens': {
                'prompt': u_sum['prompt_tokens'] + u_ent['prompt_tokens'] + u_rca['prompt_tokens'],
                'output': u_sum['output_tokens'] + u_ent['output_tokens'] + u_rca['output_tokens'],
                'thoughts': u_sum['thoughts_tokens'] + u_ent['thoughts_tokens'] + u_rca['thoughts_tokens'],
                'total': case_tokens,
            },
        })

    rca_out_file = os.path.join(out_dir, 'rca_results.jsonl')
    with open(rca_out_file, 'w', encoding='utf-8') as f:
        for r in rca_results:
            f.write(json.dumps(r) + '\n')

    recall_out_file = os.path.join(out_dir, config.get('entity_recall', {}).get('recall_output_file', 'recall_results.jsonl').replace('outputs/', ''))
    with open(recall_out_file, 'w', encoding='utf-8') as f:
        for r in recall_logs:
            f.write(json.dumps(r) + '\n')

    online_stats = llm.summary_stats()
    with open(os.path.join(out_dir, 'online_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(online_stats, f, indent=2)

    logger.info(f'Saved {len(rca_results)} online RCA predictions to {rca_out_file}')
    evaluate_results(config)


def main():
    args = parse_args()
    config = load_config(args.config)
    config = merge_args_with_config(args, config)
    run_rca_inference(config)


if __name__ == '__main__':
    main()
