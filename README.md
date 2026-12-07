# 基于商品语义向量与近期行为加权的个性化推荐

这是基于 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 开展的个人扩展项目。它复用仓库提供的 Amazon 商品预计算语义向量，实现近期行为加权的 Top-K 排序、离线评估和本地交互演示。该目录可作为独立 GitHub 仓库的项目根目录。

## 项目边界

- 上游提供：MiniOneRec 框架、数据处理产物及预计算商品语义向量。
- 个人实现：热门基线、历史向量加权、Top-K 排序与评估、近期权重消融、跨类别评估和 Streamlit 演示。
- 本项目没有从头训练或复现 MiniOneRec 的 SFT/RL 大模型流程。使用和分发上游内容时遵守仓库 Apache-2.0 许可证并保留原作者归属。

## 目录

```text
personal_recommender/
├── app.py                 # Streamlit 交互演示
├── recommender.py         # 用户向量、Top-K 排序和评估函数
├── final_test.py          # 可复现的离线评估入口
├── recommend_demo.py      # 命令行推荐与解释示例
└── experiments/           # 早期基线和近期权重探索脚本
```

数据和向量需要放在项目根目录的 `data/Amazon/` 下。以下命令均从 **本项目根目录** 执行。当前在 MiniOneRec 工作区开发时，本目录的上一级就是上游仓库根目录；单独发布后，将本目录内容作为新仓库根目录，并按下方清单准备数据。

## 环境与依赖

记录本项目已验证的环境：Python 3.12.4、NumPy 2.4.4、Streamlit 1.68.0。可在仓库根目录建立独立虚拟环境并安装本子项目依赖：

```powershell
python -m venv .venv-recommender
.\.venv-recommender\Scripts\python.exe -m pip install -r requirements.txt
```

Windows PowerShell 可能会禁止运行虚拟环境的激活脚本；无需更改执行策略，直接使用虚拟环境中的 `python.exe` 即可。后续运行命令时也使用该解释器。

## 数据文件

数据和向量不纳入项目 Git 仓库（已由本目录 `.gitignore` 排除）。评估脚本需要：

```text
data/Amazon/train/{Office_Products,Industrial_and_Scientific}_5_2016-10-2018-11.csv
data/Amazon/valid/{Office_Products,Industrial_and_Scientific}_5_2016-10-2018-11.csv
data/Amazon/test/{Office_Products,Industrial_and_Scientific}_5_2016-10-2018-11.csv
data/Amazon/index/{Office_Products,Industrial_and_Scientific}.emb-qwen-td.npy
```

命令行演示和 Streamlit 页面还需要 `data/Amazon/index/Office_Products.item.json`。向量数组的行号必须与数据中的商品 ID 对齐。本项目说明的是预计算向量消费方式；发布到独立 GitHub 仓库时不要直接提交数据与向量文件，先确认上游数据的获取及再分发条件，并提供数据准备说明。

## 运行

```powershell
# 离线评估示例
.\.venv-recommender\Scripts\python.exe final_test.py --dataset Office_Products --split valid --gamma 2 --k 10

# 命令行推荐示例
.\.venv-recommender\Scripts\python.exe recommend_demo.py --history 283,1459,1744 --gamma 2 --k 5

# 本地交互页面（需安装 Streamlit）
.\.venv-recommender\Scripts\python.exe -m streamlit run app.py
```

## 实验摘要

Office Products 验证集选择 `gamma=2` 后，近期加权语义方案 HR@10/NDCG@10 为 `0.15886/0.09718`，热门基线为 `0.04686/0.02262`。冻结参数后，Office Products 测试集为 `0.11344/0.06283`，Industrial & Scientific 测试集为 `0.11538/0.06690`。上游实现与许可证信息请见 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec)。
