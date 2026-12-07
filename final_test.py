import ast
import argparse
import csv
import math
import numpy as np
from collections import Counter
try:
    from personal_recommender.recommender import (
        build_user_vectors,
        rank_topk,
        evaluate_topk,
    )
except ModuleNotFoundError:
    from recommender import build_user_vectors, rank_topk, evaluate_topk



parser = argparse.ArgumentParser()
parser.add_argument(
    "--split",
    choices=("valid", "test"),
    default="valid",
    help="Evaluation split",
)

parser.add_argument(
    "--k",
    type=int,
    default=10,
    help="Top-K cutoff",
)

parser.add_argument(
    "--gamma",
    type=float,
    default=2.0,
    help="Recency-weight exponent",
)


parser.add_argument(
    "--dataset",
    choices=("Office_Products", "Industrial_and_Scientific"),
    default="Office_Products",
    help="Amazon product category",
)


args = parser.parse_args()
if args.k < 1:
    parser.error("--k must be at least 1")

if args.gamma < 0:
    parser.error("--gamma must be non-negative")
data_file = f"{args.dataset}_5_2016-10-2018-11.csv"

evaluation_path = f"data/Amazon/{args.split}/{data_file}"
embedding_path = f"data/Amazon/index/{args.dataset}.emb-qwen-td.npy"

with open(evaluation_path, encoding="utf-8", newline="") as file:
    evaluation_rows = list(csv.DictReader(file))

item_vectors = np.load(embedding_path).astype(np.float32)
item_vectors /= np.linalg.norm(item_vectors, axis=1, keepdims=True)

histories = [
    ast.literal_eval(row["history_item_id"])
    for row in evaluation_rows
]

user_vectors = build_user_vectors(
    item_vectors,
    histories,
    args.gamma,
)
user_vectors /= np.linalg.norm(user_vectors, axis=1, keepdims=True)

scores = user_vectors @ item_vectors.T
train_path = f"data/Amazon/train/{data_file}"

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
targets = [int(row["item_id"]) for row in evaluation_rows]
for alpha, label in ((0.0, "popularity"), (1.0, "semantic")):
    combined_scores = (
        alpha * semantic_scores
        + (1 - alpha) * popularity_scores[None, :]
    )
    topk_items = rank_topk(combined_scores, args.k)

    metrics = evaluate_topk(topk_items, targets, histories)

    print(
        f"{label}: HR@{args.k}={metrics['hr']:.5f}, "
        f"NDCG@{args.k}={metrics['ndcg']:.5f}"
    )
    print(
        f"{label} HR@{args.k} by history length:",
        metrics["history_bucket_hr"],
    )
