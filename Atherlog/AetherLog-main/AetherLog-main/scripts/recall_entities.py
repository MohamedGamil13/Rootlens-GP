import json
import os
import sys

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils.embeddings import TfidfEmbedder


class KGEntityRetriever:
    """Context-aware Top-K KG entity retriever using TF-IDF cosine similarity."""

    def __init__(self, embedder_path: str, vectors_path: str, kg_json_path: str):
        self.embedder = TfidfEmbedder.load(embedder_path)
        data = np.load(vectors_path, allow_pickle=True)
        self.kg_entities = data['entities'].tolist()
        self.kg_vectors = data['vectors']

        with open(kg_json_path, 'r', encoding='utf-8') as f:
            kg_data = json.load(f)

        self.node_info = {n['entity']: n for n in kg_data.get('nodes', [])}
        self.neighbors = {}
        for edge in kg_data.get('edges', []):
            h, r, t = edge['head'], edge['relation'], edge['tail']
            self.neighbors.setdefault(h, []).append(f'({h}, {r}, {t})')
            self.neighbors.setdefault(t, []).append(f'({h}, {r}, {t})')

    def recall(self, query_entities, top_k: int = 3):
        if not self.kg_entities or not query_entities:
            return []

        q_vecs = self.embedder.transform(query_entities)
        sim_mat = cosine_similarity(q_vecs, self.kg_vectors)  # (num_query, num_kg)

        best_per_kg = sim_mat.max(axis=0)
        best_q_idx = sim_mat.argmax(axis=0)

        k = min(int(top_k), len(self.kg_entities))
        top_idx = np.argsort(best_per_kg)[-k:][::-1]

        recalled = []
        for idx in top_idx:
            ent = self.kg_entities[int(idx)]
            score = float(best_per_kg[int(idx)])
            matched_q = query_entities[int(best_q_idx[int(idx)])]
            info = self.node_info.get(ent, {})
            recalled.append({
                'kg_entity': ent,
                'similarity': round(score, 4),
                'matched_query_entity': matched_q,
                'associated_fault_types': info.get('fault_types', {}),
                'associated_services': info.get('services', {}),
                'kg_triples': self.neighbors.get(ent, [])[:4],
            })
        return recalled
