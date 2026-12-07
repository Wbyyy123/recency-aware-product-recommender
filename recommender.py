import numpy as np


def build_user_vectors(item_vectors, histories, gamma):
    profiles = []

    for history in histories:
        weights = np.arange(
            1,
            len(history) + 1,
            dtype=np.float32,
        ) ** gamma
        profile = np.average(
            item_vectors[history],
            axis=0,
            weights=weights,
        )
        profiles.append(profile)

    profiles = np.stack(profiles)
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    return profiles / norms

def rank_topk(scores, k):
    return np.argsort(-scores, axis=1)[:, :k]

def evaluate_topk(topk_items, targets, histories):
    total = len(targets)
    if total == 0:
        raise ValueError("Cannot evaluate an empty target list")

    hits = 0
    ndcg_sum = 0.0
    buckets = {
        "1": [0, 0],
        "2-3": [0, 0],
        "4+": [0, 0],
    }

    for ranked_items, target, history in zip(topk_items, targets, histories):
        history_length = len(history)
        bucket_name = (
            "1" if history_length == 1
            else "2-3" if history_length <= 3
            else "4+"
        )
        buckets[bucket_name][1] += 1

        positions = np.flatnonzero(ranked_items == target)
        if positions.size > 0:
            rank = int(positions[0]) + 1
            hits += 1
            ndcg_sum += 1 / np.log2(rank + 1)
            buckets[bucket_name][0] += 1

    return {
        "hr": hits / total,
        "ndcg": ndcg_sum / total,
        "history_bucket_hr": {
            name: round(hit_count / count, 4)
            for name, (hit_count, count) in buckets.items()
        },
    }