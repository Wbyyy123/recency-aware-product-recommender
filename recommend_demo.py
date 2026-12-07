import argparse
import json
import numpy as np

try:
    from personal_recommender.recommender import build_user_vectors, rank_topk
except ModuleNotFoundError:
    from recommender import build_user_vectors, rank_topk


parser = argparse.ArgumentParser()
parser.add_argument(
    "--history",
    required=True,
    help="Comma-separated item IDs, e.g. 283,1459",
)
parser.add_argument("--k", type=int, default=10)
parser.add_argument("--gamma", type=float, default=2.0)
args = parser.parse_args()

history = [int(item_id) for item_id in args.history.split(",")]

item_vectors = np.load(
    "data/Amazon/index/Office_Products.emb-qwen-td.npy"
).astype(np.float32)
item_vectors /= np.linalg.norm(item_vectors, axis=1, keepdims=True)

items = json.load(
    open("data/Amazon/index/Office_Products.item.json", encoding="utf-8")
)

user_vector = build_user_vectors(item_vectors, [history], args.gamma)
scores = user_vector @ item_vectors.T

scores[0, history] = -np.inf
recommended_ids = rank_topk(scores, args.k)[0]

for rank, item_id in enumerate(recommended_ids, start=1):
    title = items[str(item_id)].get("title", f"Item {item_id}")
    history_similarities = item_vectors[history] @ item_vectors[item_id]
    closest_history_index = int(np.argmax(history_similarities))
    closest_history_id = history[closest_history_index]
    closest_history_title = items[str(closest_history_id)].get(
        "title",
        f"Item {closest_history_id}",
    )
    reason_score = history_similarities[closest_history_index]

    print(
        f"{rank}. {title}\n"
        f"   与历史商品最相似：{closest_history_title} "
        f"(cosine={reason_score:.4f})\n"
        f"   个性化排序分数：{scores[0, item_id]:.4f}"
    )
