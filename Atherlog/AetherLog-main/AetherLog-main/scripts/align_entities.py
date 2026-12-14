import numpy as np
from sklearn.cluster import DBSCAN


def align_entities_dbscan(entities, embeddings, eps=0.55, min_samples=2):
    """
    Semantic entity aggregation via DBSCAN clustering (cosine distance) and
    centroid-based canonical selection, following AetherLog Section III-A3 & III-A4.
    """
    if len(entities) == 0:
        return {}, {}, {'original_count': 0, 'aligned_count': 0, 'reduction_pct': 0.0, 'n_clusters': 0}

    if len(entities) == 1:
        e = entities[0]
        return {e: e}, {e: [e]}, {'original_count': 1, 'aligned_count': 1, 'reduction_pct': 0.0, 'n_clusters': 0}

    clustering = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric='cosine')
    labels = clustering.fit_predict(embeddings)

    clusters = {}
    for idx, lbl in enumerate(labels):
        if lbl == -1:
            continue
        clusters.setdefault(int(lbl), []).append(idx)

    entity_to_canonical = {}
    canonical_to_members = {}

    for _, idxs in sorted(clusters.items()):
        cluster_vecs = embeddings[idxs]
        centroid = np.mean(cluster_vecs, axis=0)
        dists = np.linalg.norm(cluster_vecs - centroid, axis=1)
        best_local = int(np.argmin(dists))
        canonical = entities[idxs[best_local]]

        members = [entities[i] for i in idxs]
        canonical_to_members[canonical] = members
        for m in members:
            entity_to_canonical[m] = canonical

    # Noise points remain singleton canonical entities
    for idx, lbl in enumerate(labels):
        if lbl == -1:
            ent = entities[idx]
            entity_to_canonical[ent] = ent
            canonical_to_members[ent] = [ent]

    orig_n = len(entities)
    aligned_n = len(canonical_to_members)
    reduction = ((orig_n - aligned_n) / orig_n * 100.0) if orig_n > 0 else 0.0

    stats = {
        'original_count': orig_n,
        'aligned_count': aligned_n,
        'reduction_pct': round(reduction, 2),
        'n_clusters': len(clusters),
        'eps': float(eps),
        'min_samples': int(min_samples),
    }
    return entity_to_canonical, canonical_to_members, stats
