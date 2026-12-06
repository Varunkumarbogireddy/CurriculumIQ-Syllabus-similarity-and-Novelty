"""Transparent novelty score:  novelty = 1 - ( w * weighted_topk_similarity + (1-w) * topic_coverage )."""
import numpy as np


def weighted_topk(sims, k=3):
    s = np.sort(np.asarray(sims))[::-1][:k]
    w = np.arange(len(s), 0, -1, dtype=float)
    return float((s * w).sum() / w.sum()) if len(s) else 0.0


def topic_coverage(extractor, course_id, other_ids, tau=0.55):
    """Share of the course's units that have a close match (cos >= tau) in ANY other course."""
    mine = extractor.rep(course_id)["unit_emb"]
    best = np.full(len(mine), -1.0)
    for oid in other_ids:
        S = mine @ extractor.rep(oid)["unit_emb"].T
        best = np.maximum(best, S.max(1))
    return float((best >= tau).mean()), best


def novelty_score(pred_sims, coverage, w=0.6, k=3):
    return float(1.0 - (w * weighted_topk(pred_sims, k) + (1 - w) * coverage))
