import math
from collections import Counter
import csv

train_path = "data/Amazon/train/Office_Products_5_2016-10-2018-11.csv"

with open(train_path, encoding="utf-8", newline="") as file:
    train_rows = list(csv.DictReader(file))

popularity = Counter(int(row["item_id"]) for row in train_rows)

print("training examples:", len(train_rows))
print("unique target items:", len(popularity))
print("top 10:", popularity.most_common(10))

validation_path = "data/Amazon/valid/Office_Products_5_2016-10-2018-11.csv"

with open(validation_path, encoding="utf-8", newline="") as file:
    validation_rows = list(csv.DictReader(file))

top10 = [item_id for item_id, _ in popularity.most_common(10)]
hits = 0
ndcg_sum = 0.0

for row in validation_rows:
    target = int(row["item_id"])
    if target in top10:
        rank = top10.index(target) + 1
        hits += 1
        ndcg_sum += 1 / math.log2(rank + 1)

print("HR@10:", hits / len(validation_rows))
print("NDCG@10:", ndcg_sum / len(validation_rows))