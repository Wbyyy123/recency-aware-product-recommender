# Recency-Aware Semantic Product Recommender

一个轻量、可解释的个性化商品推荐项目：根据用户最近浏览或购买的商品语义向量构造兴趣画像，再对候选商品进行 Top-K 排序。项目包含热门基线、离线评估、近期行为权重实验、命令行示例和 Streamlit 演示。

本项目基于 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 的 Amazon 商品数据与预计算商品向量开展个人扩展。这里没有从头训练或复现 MiniOneRec 的 SFT/RL 大模型流程。

## 项目结构

```text
.
├── app.py                            # Streamlit 交互演示
├── recommender.py                    # 用户画像、Top-K 排序和评估函数
├── final_test.py                     # 离线评估入口
├── recommend_demo.py                 # 命令行推荐示例
├── experiments/                      # 热门、语义和近期权重对照实验
├── requirements.txt
├── LICENSE                           # Apache-2.0
└── data/                             # 本地准备；不提交到 Git
```

## 方法

对长度为 $L$ 的用户历史 $[i_1,\ldots,i_L]$，取商品向量 $e_{i_t}$ 并按时间位置赋权：

$$
u = \frac{\sum_{t=1}^{L} t^{\gamma} e_{i_t}}{\sum_{t=1}^{L} t^{\gamma}}.
$$

随后使用余弦相似度 $s(u,j)=\cos(u,e_j)$ 对商品排序。较大的 $\gamma$ 会更强调最近的历史商品。主评估采用 HR@K 和 NDCG@K；热门基线只使用训练集目标商品频次。评估允许历史商品再次推荐，以符合 next-item prediction 中可能发生重复交互的设置。

## 实验结果

在 Office Products 验证集上选择 $\gamma=2$，之后冻结参数：

| 数据集与切分 | 方法 | HR@10 | NDCG@10 |
| --- | --- | ---: | ---: |
| Office Products valid | 训练集热门 | 0.04686 | 0.02262 |
| Office Products valid | 近期加权语义 | **0.15886** | **0.09718** |
| Office Products test | 训练集热门 | 0.03822 | 0.01778 |
| Office Products test | 近期加权语义 | **0.11344** | **0.06283** |
| Industrial & Scientific test | 训练集热门 | 0.05670 | 0.04122 |
| Industrial & Scientific test | 近期加权语义 | **0.11538** | **0.06690** |

Industrial & Scientific 使用同一组冻结参数做跨类别测试。所有数据集统计均按各自训练切分计算；公开仓库不包含原始数据或向量文件。

## 环境安装

已验证环境：Python 3.12.4、NumPy 2.4.4、Streamlit 1.68.0。请从仓库根目录运行：

```powershell
python -m venv .venv-recommender
.\.venv-recommender\Scripts\python.exe -m pip install -r requirements.txt
```

若 PowerShell 禁止执行 `Activate.ps1`，无需修改执行策略，直接调用虚拟环境中的 `python.exe` 即可。

## 准备数据

数据和向量应放在仓库根目录的 `data/Amazon/` 下：

```text
data/Amazon/train/{Office_Products,Industrial_and_Scientific}_5_2016-10-2018-11.csv
data/Amazon/valid/{Office_Products,Industrial_and_Scientific}_5_2016-10-2018-11.csv
data/Amazon/test/{Office_Products,Industrial_and_Scientific}_5_2016-10-2018-11.csv
data/Amazon/index/{Office_Products,Industrial_and_Scientific}.emb-qwen-td.npy
data/Amazon/index/Office_Products.item.json   # CLI 演示和 Streamlit 页面需要
```

`.npy` 向量的行号必须与商品 ID 对齐。数据与向量不会随仓库分发；请按 [MiniOneRec 项目说明](https://github.com/AkaliKong/MiniOneRec)自行获取，并遵循相应的数据使用与再分发条件。

## 运行

```powershell
# Office Products 验证集
.\.venv-recommender\Scripts\python.exe final_test.py --dataset Office_Products --split valid --gamma 2 --k 10

# Office Products 测试集
.\.venv-recommender\Scripts\python.exe final_test.py --dataset Office_Products --split test --gamma 2 --k 10

# Industrial & Scientific 测试集
.\.venv-recommender\Scripts\python.exe final_test.py --dataset Industrial_and_Scientific --split test --gamma 2 --k 10

# 个性化推荐示例
.\.venv-recommender\Scripts\python.exe recommend_demo.py --history 283,1459,1744 --gamma 2 --k 5

# 本地交互页面
.\.venv-recommender\Scripts\python.exe -m streamlit run app.py
```

Streamlit 页面可选择多件历史商品，调节近期权重 $\gamma$ 和推荐数量 $K$，并查看推荐商品、排序分数及最相似的历史商品。

## 许可与致谢

本项目的许可见 [LICENSE](LICENSE)。项目基于 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 的开源框架和预计算资源开展；上游训练框架与大模型流程归原项目作者所有。Amazon 数据及预计算向量的权利与使用条件以数据来源说明为准。
