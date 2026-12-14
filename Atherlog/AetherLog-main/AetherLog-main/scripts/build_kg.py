import argparse
import json
import logging
import os
import sys
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
from tqdm import tqdm

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from configs.config_parser import load_config, merge_args_with_config
from scripts.align_entities import align_entities_dbscan
from utils.embeddings import TfidfEmbedder
from utils.llm_client import GeminiClient

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('AetherLog')


OFFLINE_COT_EXTRACTION_PROMPT = """You are an expert distributed systems SRE building a Root Cause Analysis (RCA) Knowledge Graph from microservice logs.

The following compressed log digest is associated with the known ground-truth fault:
- System: {system}
- Root Cause Service: "{root_service}"
- Fault Type: "{fault_type}"

First, reason step-by-step through the causal chain from the injected fault ({fault_type} on {root_service}) to the observed log symptoms across services.
Then extract concise, reusable fault-relevant entities (e.g., failure modes, error signals, resource bottlenecks, protocols, affected components/services) and directed semantic causal/behavioral relations as (head, relation, tail) triples.

Log Digest:
{log_digest}

Return valid JSON strictly matching this schema:
{{
  "reasoning": "step-by-step causal analysis",
  "entities": ["entity1", "entity2", "..."],
  "relations": [
    ["Head Entity", "relation_type", "Tail Entity"]
  ]
}}
Guidelines:
- Keep each entity concise (2-6 words), descriptive, and generalizable across similar faults (avoid raw UUIDs or timestamps).
- Extract 5 to 12 key entities and 4 to 10 directed relations using snake_case relation labels such as causes, triggers, leads_to, blocks, affects, manifests_as, propagates_to.
"""


def _clean_entity(text: str, min_len: int = 2) -> str:
    s = ' '.join(str(text).strip().split())
    if len(s) < min_len:
        return ''
    return s


def build_knowledge_graph(config):
    out_dir = os.path.abspath(os.path.join(BASE_DIR, config['output_dir']))
    os.makedirs(out_dir, exist_ok=True)
    train_file = os.path.join(out_dir, 'train_logs.jsonl')
    if not os.path.exists(train_file):
        raise FileNotFoundError(f'Missing {train_file}. Run preprocess.py first.')

    with open(train_file, 'r', encoding='utf-8') as f:
        train_cases = [json.loads(line) for line in f]
    logger.info(f'Loaded {len(train_cases)} training cases for offline KG construction.')

    llm = GeminiClient(config['llm'])
    min_len = config.get('entity_extraction', {}).get('min_entity_len', 2)

    raw_entities_order = []
    seen_lower = {}
    raw_triples = []  # (head, rel, tail, case_meta)
    entity_case_links = defaultdict(lambda: {'fault_types': Counter(), 'services': Counter(), 'systems': Counter()})
    extraction_records = []

    for case in tqdm(train_cases, desc='Offline LLM Entity & Relation Extraction'):
        prompt = OFFLINE_COT_EXTRACTION_PROMPT.format(
            system=case['system'],
            root_service=case['root_service'],
            fault_type=case['fault_type'],
            log_digest=case['log_digest'],
        )
        parsed, usage = llm.generate(prompt, expect_json=True, stage='offline_extract')

        ents = []
        for raw_e in parsed.get('entities', []):
            e = _clean_entity(raw_e, min_len=min_len)
            if not e:
                continue
            key = e.lower()
            if key not in seen_lower:
                seen_lower[key] = e
                raw_entities_order.append(e)
            canon_surface = seen_lower[key]
            ents.append(canon_surface)
            entity_case_links[canon_surface]['fault_types'][case['fault_type']] += 1
            entity_case_links[canon_surface]['services'][case['root_service']] += 1
            entity_case_links[canon_surface]['systems'][case['system']] += 1

        rels = []
        for item in parsed.get('relations', []):
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                continue
            h = _clean_entity(item[0], min_len=min_len)
            r = '_'.join(str(item[1]).strip().lower().split())
            t = _clean_entity(item[2], min_len=min_len)
            if not (h and r and t):
                continue
            for node in (h, t):
                k = node.lower()
                if k not in seen_lower:
                    seen_lower[k] = node
                    raw_entities_order.append(node)
                entity_case_links[seen_lower[k]]['fault_types'][case['fault_type']] += 1
                entity_case_links[seen_lower[k]]['services'][case['root_service']] += 1
                entity_case_links[seen_lower[k]]['systems'][case['system']] += 1
            h_s, t_s = seen_lower[h.lower()], seen_lower[t.lower()]
            raw_triples.append((h_s, r, t_s, case))
            rels.append([h_s, r, t_s])

        extraction_records.append({
            'case_id': case['case_id'],
            'system': case['system'],
            'root_service': case['root_service'],
            'fault_type': case['fault_type'],
            'reasoning': parsed.get('reasoning', ''),
            'entities': ents,
            'relations': rels,
            'usage': usage,
        })

    logger.info(f'Extracted {len(raw_entities_order)} unique surface entities and {len(raw_triples)} raw triples.')

    # Step 2: TF-IDF Entity Representation Learning
    emb_cfg = config.get('embedding', {})
    embedder = TfidfEmbedder(
        word_ngram_range=emb_cfg.get('word_ngram_range', [1, 2]),
        char_ngram_range=emb_cfg.get('char_ngram_range', [3, 5]),
        max_features=emb_cfg.get('max_features', 8000),
    )
    entity_vecs = embedder.fit_transform(raw_entities_order)
    embedder_path = os.path.abspath(os.path.join(BASE_DIR, emb_cfg.get('save_path', 'outputs/tfidf_embedder.pkl')))
    embedder.save(embedder_path)

    # Step 3 & 4: DBSCAN Clustering + Centroid-based Entity Normalization
    align_cfg = config.get('alignment', {})
    e2c, c2m, align_stats = align_entities_dbscan(
        raw_entities_order,
        entity_vecs,
        eps=align_cfg.get('eps', 0.55),
        min_samples=align_cfg.get('min_samples', 2),
    )
    logger.info(
        f"Entity alignment: {align_stats['original_count']} -> {align_stats['aligned_count']} "
        f"({align_stats['reduction_pct']}% reduction across {align_stats['n_clusters']} clusters)"
    )

    alignment_path = os.path.abspath(os.path.join(BASE_DIR, align_cfg.get('output_mapping', 'outputs/entity_alignment.json')))
    with open(alignment_path, 'w', encoding='utf-8') as f:
        json.dump({'stats': align_stats, 'entity_to_canonical': e2c, 'canonical_to_members': c2m}, f, indent=2)

    # Step 5: Redundancy-Free KG Construction (consolidate duplicate edges by most frequent relation)
    kg = nx.DiGraph()
    node_meta = defaultdict(lambda: {'members': [], 'fault_types': Counter(), 'services': Counter(), 'systems': Counter()})
    for canon, members in c2m.items():
        node_meta[canon]['members'] = members
        for m in members:
            node_meta[canon]['fault_types'].update(entity_case_links[m]['fault_types'])
            node_meta[canon]['services'].update(entity_case_links[m]['services'])
            node_meta[canon]['systems'].update(entity_case_links[m]['systems'])
        kg.add_node(
            canon,
            fault_types=dict(node_meta[canon]['fault_types']),
            services=dict(node_meta[canon]['services']),
            systems=dict(node_meta[canon]['systems']),
        )

    edge_rel_counts = defaultdict(Counter)
    edge_first_seen = {}
    for h, r, t, _ in raw_triples:
        ch, ct = e2c[h], e2c[t]
        if ch == ct:
            continue
        pair = (ch, ct)
        edge_rel_counts[pair][r] += 1
        if pair not in edge_first_seen:
            edge_first_seen[pair] = r

    edges_list = []
    for (ch, ct), counts in edge_rel_counts.items():
        max_freq = max(counts.values())
        top_rels = [rel for rel, cnt in counts.items() if cnt == max_freq]
        chosen_rel = edge_first_seen[(ch, ct)] if edge_first_seen[(ch, ct)] in top_rels else top_rels[0]
        kg.add_edge(ch, ct, relation=chosen_rel, weight=int(sum(counts.values())))
        edges_list.append({
            'head': ch,
            'relation': chosen_rel,
            'tail': ct,
            'weight': int(sum(counts.values())),
        })

    canonical_entities = list(c2m.keys())
    canonical_vecs = embedder.transform(canonical_entities)

    kg_cfg = config.get('knowledge_graph', {})
    kg_json_path = os.path.abspath(os.path.join(BASE_DIR, kg_cfg.get('kg_json_file', 'outputs/kg.json')))
    kg_edge_path = os.path.abspath(os.path.join(BASE_DIR, kg_cfg.get('kg_output_file', 'outputs/kg.edgelist')))
    kg_vec_path = os.path.abspath(os.path.join(BASE_DIR, kg_cfg.get('entity_vectors_file', 'outputs/kg_entity_vectors.npz')))

    kg_payload = {
        'nodes': [
            {
                'entity': n,
                'members': node_meta[n]['members'],
                'fault_types': dict(node_meta[n]['fault_types']),
                'services': dict(node_meta[n]['services']),
                'systems': dict(node_meta[n]['systems']),
            }
            for n in canonical_entities
        ],
        'edges': edges_list,
    }
    with open(kg_json_path, 'w', encoding='utf-8') as f:
        json.dump(kg_payload, f, indent=2)

    nx.write_edgelist(kg, kg_edge_path, data=['relation', 'weight'])
    np.savez(kg_vec_path, entities=np.array(canonical_entities, dtype=object), vectors=canonical_vecs)

    llm_stats = llm.summary_stats()
    offline_stats = {
        'train_cases': len(train_cases),
        'alignment': align_stats,
        'kg_nodes': kg.number_of_nodes(),
        'kg_edges': kg.number_of_edges(),
        'raw_triples': len(raw_triples),
        'llm_usage': llm_stats,
    }
    with open(os.path.join(out_dir, 'offline_kg_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(offline_stats, f, indent=2)
    with open(os.path.join(out_dir, 'offline_extractions.jsonl'), 'w', encoding='utf-8') as f:
        for rec in extraction_records:
            f.write(json.dumps(rec) + '\n')

    logger.info(f'Built KG with {kg.number_of_nodes()} nodes and {kg.number_of_edges()} edges. Saved to {kg_json_path}')
    logger.info(f"Offline Gemini usage: {llm_stats['calls']} calls, {llm_stats['total_tokens']} tokens, {llm_stats['total_latency_s']}s")
    return kg


def main():
    from configs.config_parser import parse_args
    parsed_args = parse_args()
    config = load_config(parsed_args.config)
    config = merge_args_with_config(parsed_args, config)
    build_knowledge_graph(config)


if __name__ == '__main__':
    main()
