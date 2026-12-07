import ast
import csv
import math
import numpy as np
from collections import Counter

validation_path = "data/Amazon/valid/Office_Products_5_2016-10-2018-11.csv"
embedding_path = "data/Amazon/index/Office_Products.emb-qwen-td.npy"

with open(validation_path, encoding="utf-8", newline="") as file:
    validation_rows = list(csv.DictReader(file))

item_vectors = np.load(embedding_path).astype(np.float32)
item_vectors /= np.linalg.norm(item_vectors, axis=1, keepdims=True)

histories = [
    ast.literal_eval(row["history_item_id"])
    for row in validation_rows
]

gamma = 2

user_vectors = np.stack([
    np.average(
        item_vectors[history],
        axis=0,
        weights=np.arange(1, len(history) + 1, dtype=np.float32) ** gamma,
    )
    for history in histories
])
user_vectors /= np.linalg.norm(user_vectors, axis=1, keepdims=True)

scores = user_vectors @ item_vectors.T
train_path = "data/Amazon/train/Office_Products_5_2016-10-2018-11.csv"

with open(train_path, encoding="utf-8", newline="") as file:
    target_counts = Counter(
        int(row["item_id"])
        for row in csv.DictReader(file)
    )

popularity_scores = np.zeros(len(item_vectors), dtype=np.float32)
for item_id, count in target_counts.items():
    popularity_scores[item_id] = np.log1p(count)

popularity_scores /= popularity_scores.max()
semantic_scores = (scores + 1) / 2
for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
    hybrid_scores = (
        alpha * semantic_scores
        + (1 - alpha) * popularity_scores[None, :]
    )
    top10 = np.argsort(-hybrid_scores, axis=1)[:, :10]

    hits = 0
    ndcg_sum = 0.0

    for index, row in enumerate(validation_rows):
        target = int(row["item_id"])
        positions = np.where(top10[index] == target)[0]

        if len(positions) > 0:
            rank = int(positions[0]) + 1
            hits += 1
            ndcg_sum += 1 / math.log2(rank + 1)

    print(
        f"alpha={alpha:.2f}",
        "HR@10:", hits / len(validation_rows),
        "NDCG@10:", ndcg_sum / len(validation_rows),
    )
for alpha, label in [(0.0, "popularity"), (1.0, "semantic")]:
    combined_scores = (
        alpha * semantic_scores
        + (1 - alpha) * popularity_scores[None, :]
    )
    ranked_items = np.argsort(-combined_scores, axis=1)[:, :10]

    buckets = {
        "1": [0, 0],
        "2-3": [0, 0],
        "4+": [0, 0],
    }

    for index, row in enumerate(validation_rows):
        history_length = len(histories[index])
        bucket_name = (
            "1" if history_length == 1
            else "2-3" if history_length <= 3
            else "4+"
        )
        target = int(row["item_id"])
        buckets[bucket_name][1] += 1

        if target in ranked_items[index]:
            buckets[bucket_name][0] += 1

    print(label, {
        name: round(hit_count / total, 4)
        for name, (hit_count, total) in buckets.items()
    })