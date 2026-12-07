import json
from pathlib import Path

import numpy as np
import streamlit as st

try:
    from personal_recommender.recommender import build_user_vectors, rank_topk
except ModuleNotFoundError:
    from recommender import build_user_vectors, rank_topk


@st.cache_resource
def load_catalog():
    index_dir = Path("data/Amazon/index")
    vectors = np.load(
        index_dir / "Office_Products.emb-qwen-td.npy"
    ).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    with open(
        index_dir / "Office_Products.item.json",
        encoding="utf-8",
    ) as file:
        items = json.load(file)

    return vectors, items


st.set_page_config(page_title="个性化商品推荐", layout="wide")
st.title("个性化商品推荐演示")
st.caption("基于商品语义向量和近期行为加权；这是轻量排序演示，不运行上游大模型训练。")

item_vectors, items = load_catalog()
item_ids = list(items)

history_ids = st.multiselect(
    "选择用户历史商品",
    options=item_ids,
    format_func=lambda item_id: (
        f"{items[item_id].get('title', f'Item {item_id}')} (ID {item_id})"
    ),
)

gamma = st.sidebar.slider(
    "近期权重 gamma",
    min_value=0.0,
    max_value=4.0,
    value=2.0,
    step=0.5,
)
k = st.sidebar.slider(
    "推荐数量 K",
    min_value=1,
    max_value=20,
    value=5,
)

if st.button("生成推荐", type="primary"):
    if not history_ids:
        st.warning("请先选择至少一件历史商品。")
    else:
        history = [int(item_id) for item_id in history_ids]
        user_vector = build_user_vectors(item_vectors, [history], gamma)
        scores = user_vector @ item_vectors.T
        scores[0, history] = -np.inf
        recommended_ids = rank_topk(scores, k)[0]

        st.subheader("推荐结果")
        for rank, item_id in enumerate(recommended_ids, start=1):
            title = items[str(item_id)].get("title", f"Item {item_id}")
            history_similarities = item_vectors[history] @ item_vectors[item_id]
            closest_index = int(np.argmax(history_similarities))
            closest_id = history[closest_index]
            closest_title = items[str(closest_id)].get(
                "title",
                f"Item {closest_id}",
            )

            st.markdown(f"**{rank}. {title}**")
            st.caption(
                f"排序分数：{scores[0, item_id]:.4f} · "
                f"最相似历史商品：{closest_title} "
                f"(cosine={history_similarities[closest_index]:.4f})"
            )
