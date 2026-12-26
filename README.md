# 课程复现：BiSim（双向多跳多路相似度协同过滤）

本仓库是在 **ReChorus 1.0** 上完成的机器学习课程大作业代码。[原框架 README](README.md) 保留在本节下方，方便对照。

- **复现论文**：Mingyang Li et al., *Revisiting Collaborative Filtering by Unleashing the Power of Similarity*, SIGIR 2026. [DOI](https://doi.org/10.1145/3805712.3809606)
- **新增模型**：[`src/models/general/BiSim.py`](src/models/general/BiSim.py)，继承 ReChorus 的 `GeneralModel`，是静态隐式反馈的 general CF 模型。
- **测试**：[`tests/test_bisim_features.py`](tests/test_bisim_features.py) 用可穷举的小图验证递归 MinHash、组相似度公式、冷启动、线性头与模型梯度；[`tests/test_bpr_loss.py`](tests/test_bpr_loss.py) 验证单负例稳定损失与多负例兼容性。
- **实验结果**：[`results/RESULTS.md`](results/RESULTS.md)（由 seed57 的全部 12 条训练日志自动生成）；逐条配置见 [`results/run_metadata.csv`](results/run_metadata.csv)。旧的 seed0 探索结果完整移入 [`results/archive_seed0/`](results/archive_seed0/RESULTS.md)，不参与新表聚合。
- **一键入口**：[`scripts/run_experiments.py`](scripts/run_experiments.py)（主实验/消融）和 [`scripts/summarize_results.py`](scripts/summarize_results.py)（汇总）。

## 1. 算法如何对应到代码

论文从 Jaccard Item-CF 出发，在用户侧和物品侧各构造两类扩展：

1. **纵向多跳**：用 `l=1..L` 跳邻域集合替代一阶邻居。
2. **横向多路**：用目标节点与历史中 `p-1` 个节点组成的 `p` 个集合的交并比，替代两两相似度的简单平均。
3. **MinHash 近似**：`K` 个独立随机排列的签名按 `sig(N^(l+1)) = min_{neighbor} sig(N^(l))` 递归；用坐标重合数估计多路 Jaccard，并利用有序抽样恒等式把组内枚举写成 `O(LdK)` 的乘积公式。
4. **预测头**：双向特征拼接（`2L(P-1)` 维），与可训练用户嵌入（默认 8 维）拼在一起送入 MLP，用 BPR Loss 训练。`--sim_head linear` 则实现论文的 `Ours-Lin` 用户特定线性头。

对应的关键实现位置：

| 论文内容 | 代码位置 |
|---|---|
| 训练图中的一跳邻域 | `build_training_adjacency` |
| 递归 MinHash 签名（式 2 与 3.4.2 节） | `build_minhash_signatures` |
| 预计算邻域、签名、统计量 | `BiSim.__init__`（注册为非持久 buffer，权重文件不用保存图统计） |
| 多路 Jaccard 估计 | `_falling_factorial_features` |
| 物品侧与用户侧双向特征 | `_extract_features` |
| 训练时动态计算 / dev-test 缓存 | `BiSim.Dataset`、`build_eval_features` |
| MLP 与 Ours-Lin | `_define_params`、`forward` |
| BPR 损失 | 继承自 `GeneralModel.loss`；单负例改用数学等价、数值稳定的 `softplus` 分支 |

## 2. 本地环境与运行

实测环境：Windows 11，Python 3.10.4，PyTorch 2.11.0+cu126，NumPy 2.2.6，pandas 2.3.3，RTX 4070 Laptop 8 GB。ReChorus 1.0 较旧，因此在 PyTorch 2 / NumPy 2 下只做了两处必要的兼容改动：`np.object`（`src/models/BaseModel.py`）以及 `np.floating/integer`（`src/utils/utils.py`）。

从仓库根目录执行：

```bash
# 1) 验证实现的正确性（无需 GPU，约 0.1 秒）
python -m unittest discover -s tests -v

# 2) 查看/运行最终 seed57 主实验；--dry-run 只打印命令
python scripts/run_experiments.py --group main --dry-run
python scripts/run_experiments.py --group main

# 3) 仅运行消融，然后从原始日志刷新表格
python scripts/run_experiments.py --group ablation
python scripts/summarize_results.py --write
```

也可以直接调用 ReChorus 入口。例如 Amazon Grocery 上的主配置（在 `src` 目录执行）：

```bash
cd src
python main.py --model_name BiSim --dataset Grocery_and_Gourmet_Food \
  --path ../data/ --gpu 0 --num_workers 0 --epoch 6 --early_stop 6 \
  --sim_l 2 --sim_p 3 --sim_k 256 --emb_size 8 --sim_head mlp --lr 0.01 \
  --batch_size 64 --eval_batch_size 256 --topk 5 --metric HR,NDCG --random_seed 57 \
  --log_file ../results/raw/BiSim_AG_MLP_L2_P3_K256_b64_lr0.01_s57.txt \
  --model_path ../results/models/BiSim_AG_MLP_L2_P3_K256_b64_lr0.01_s57.pt
```

`--sim_l L --sim_p P --sim_k K` 三个新参数分别对应论文的邻域跳数、最大组大小和 MinHash 长度。未设 `--sim_head linear` 时默认 MLP 宽度为 `[64,32]`，可用 `--mlp_hidden '[16]'` 覆盖。当前实现固定使用 ReChorus 的“1 个正例 + 99 个负例”采样排名协议，`test_all > 0` 会明确报错，以免被误当成论文的全排序结果。

**最终 seed57 配置。** 为回应用户“除数据集外尽量与原论文一致”的要求，最终实验统一使用 `Adam, lr=0.01, batch_size=64, max_epochs=6, num_neg=1, random_seed=57`；BiSim 使用 8 维用户嵌入和完整 MLP 预测头，不使用梯度裁剪。特征超参观论文表 3/图 4–5 的敏感性趋势，AG 取 `L=2,P=3,K=256`，ML1M 取 `L=2,P=4,K=128`。旧版 ML1M 的 MLP 在第 3 轮变成 `loss=nan`；单负例 BPR 原来写成 `-log(sigmoid(margin))`，极端样本在 float32 下先下溢再取对数会得到 `inf/NaN`。现在 `GeneralModel.loss` 对 `num_neg=1` 采用严格等价的 `softplus(-margin)`，并对极端值和梯度做了单元测试；完整的 6 轮 ML1M 运行均无 NaN。

## 3. 最终实验设计、基线与口径

- **目标模型** BiSim 在 Amazon Grocery（AG）和 MovieLens 1M（ML1M）上运行；**框架同类基线**为 `GeneralModel` 中的 BPRMF 与 NeuMF，基线模型代码未改动。
- 统一 ReChorus 1.0 的预处理、训练/验证/测试划分和 `HR@5`/`NDCG@5` 入口；每个实验固定 `random_seed=57`，用 dev 上 `NDCG@5` 最优的 checkpoint 报告 test。
- **对齐论文**：Adam、`lr=0.01`、`batch=64`、最多 6 轮、每正例 1 个负例、8 维用户嵌入、MLP 预测头、无梯度裁剪；BiSim 用 `L=2`，AG 用 `P=3,K=256`，ML1M 用 `P=4,K=128`。
- **保留框架约束**：数据集为课程框架自带的 AG/ML1M，划分与候选集来自 ReChorus，不是论文的 Gowalla/Amazon-Book/Tmall。论文是 `Recall/NDCG@20、@40` 全排序，本次是“1 正 + 99 负”采样的 `HR/NDCG@5`；论文报告 5 次平均，本次是单种子。这些差异决定了当前数字不能与论文表 3 横向比较。
- **基线训练预算的限制**：BPRMF/NeuMF 的嵌入维度、正则等沿用框架常见设置，但同样只训练 6 轮以匹配论文设置。旧 seed0 档案显示给它们更长训练时间后成绩会明显提高，因此本文不能把新表中对 6 轮基线的领先解释为方法本身稳定优越。这是一次**按论文训练设置重跑的课程复现**，不是严格调优后的 SOTA 比较。

## 4. seed57 主结果（论文对齐设置，单次运行）

| 数据集 | 模型 | 最佳轮次 | dev HR@5 | dev NDCG@5 | test HR@5 | test NDCG@5 |
|---|---|---:|---:|---:|---:|---:|
| AG | BiSim（MLP，L2/P3/K256） | 1 | 0.3808 | 0.2718 | **0.3192** | **0.2165** |
| AG | BPRMF | 6 | 0.2744 | 0.1931 | 0.2257 | 0.1539 |
| AG | NeuMF | 2 | 0.2870 | 0.1966 | 0.2449 | 0.1658 |
| ML1M | BiSim（MLP，L2/P4/K128） | 6 | 0.4717 | 0.3203 | **0.4404** | **0.2943** |
| ML1M | BPRMF | 5 | 0.3349 | 0.2190 | 0.3174 | 0.2057 |
| ML1M | NeuMF | 6 | 0.4535 | 0.3069 | 0.4399 | 0.2915 |

与旧 seed0 探索档案对照（**旧实验超参、轮数和预测头不同，不能把差距单独归因于种子**）：

| 数据集 | 版本 | BiSim | BPRMF | NeuMF |
|---|---|---:|---:|---:|
| AG | 旧 seed0：`lr=.001,b256` 或官方长训 | 0.3146 / 0.2134（6轮 MLP） | 0.3547 / 0.2481（169轮） | 0.3287 / 0.2247（39轮） |
| AG | 新 seed57：`lr=.01,b64` 统一6轮 | 0.3192 / 0.2165 | 0.2257 / 0.1539 | 0.2449 / 0.1658 |
| ML1M | 旧 seed0：线性头、`lr=.001,b256`；基线30轮 | 0.3785 / 0.2626 | 0.5053 / 0.3496 | 0.4924 / 0.3402 |
| ML1M | 新 seed57：MLP、`lr=.01,b64` 统一6轮 | 0.4404 / 0.2943 | 0.3174 / 0.2057 | 0.4399 / 0.2915 |

（每格为 test HR@5 / NDCG@5。）新设置下 AG 的 BiSim 领先两个短训基线，ML1M 上 BiSim 略高于 NeuMF（HR 高 0.0005、NDCG 高 0.0028，单种子下只能说是接近）；ML1M 的 MLP 头现已稳定完成 6 轮。旧 seed0 的长训基线仍应保留作稳健性提醒，不能只挑有利的 6 轮结果下结论。

### AG 的 seed57 特征/预测头消融

| L | P | K | 预测头 | 最佳轮次 | dev HR@5 / NDCG@5 | test HR@5 / NDCG@5 |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 2 | 256 | MLP | 1 | 0.4066 / 0.2857 | **0.3463 / 0.2301** |
| 2 | 2 | 256 | MLP | 1 | 0.3735 / 0.2668 | 0.3073 / 0.2091 |
| 2 | 3 | 256 | MLP（主配置） | 1 | 0.3808 / 0.2718 | 0.3192 / 0.2165 |
| 2 | 4 | 256 | MLP | 4 | 0.3740 / 0.2696 | 0.3073 / 0.2107 |
| 2 | 4 | 128 | MLP | 5 | 0.3733 / 0.2686 | 0.3129 / 0.2123 |
| 2 | 3 | 256 | linear | 4 | 0.3800 / 0.2696 | 0.3263 / 0.2193 |
| 2 | 3 | 256 | MLP 宽16 | 6 | 0.3748 / 0.2686 | 0.3084 / 0.2103 |

**诚实结论与局限。** 在本课程的采样 top-5 协议、6 轮短预算和单种子下，AG 上最简单的 `L=1,P=2` 一阶二路反而最高，增加多跳/组大小并未稳定提升；线性头也略高于同特征 MLP。这复现的是方法机制和实验流程，并没有复现论文所声称的性能优势。可能原因包括数据集/候选与指标不同、论文超参从 Gowalla 等迁移、6 轮欠训练及模型细节未公开；单种子和只看一次 test 也足以产生波动。完整结果以 [`results/RESULTS.md`](results/RESULTS.md) 为准，全部原始训练日志在 [`results/raw/`](results/raw/)，旧探索记录在 [`results/archive_seed0/`](results/archive_seed0/RESULTS.md)。

---

![logo](./log/_static/logo.png)
---

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

ReChorus is a general PyTorch framework for Top-K recommendation with implicit feedback, especially for research purpose. It aims to provide a fair benchmark to compare different state-of-the-art algorithms. We hope this can partially alleviate the problem that different papers adopt non-comparable experimental settings, so as to form a "Chorus" of recommendation algorithms. 

This framework is especially suitable for researchers to compare algorithms under the same experimental setting, and newcomers to get familiar with classical methods. The characteristics of our framework can be summarized as follows:

- **Swift**: concentrate on your model design ***in a single file*** and implement new models quickly.

- **Easy**: the framework is accomplished in ***less than a thousand lines of code***, which is easy to use with clean codes and adequate comments.

- **Efficient**: multi-thread batch preparation, special implementations for the evaluation, and around 90% GPU utilization during training for deep models.

- **Flexible**: implement new readers or runners for different datasets and experimental settings, and each model can be assigned with specific helpers.

## Structre

Generally, ReChorus decomposes the whole process into three modules:

- [Reader](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/helpers/BaseReader.py): read dataset into DataFrame and append necessary information to each instance
- [Runner](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/helpers/BaseRunner.py): control the training process and model evaluation
- [Model](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/BaseModel.py): define how to generate ranking scores and prepare batches

![logo](./log/_static/module.png)

## Getting Started

1. Install [Anaconda](https://docs.conda.io/en/latest/miniconda.html) with Python >= 3.5
2. Clone the repository

```bash
git clone https://github.com/THUwangcy/ReChorus.git
```

3. Install requirements and step into the `src` folder

```bash
cd ReChorus
pip install -r requirements.txt
cd src
```

4. Run model with the build-in dataset

```bash
python main.py --model_name BPRMF --emb_size 64 --lr 1e-3 --l2 1e-6 --dataset Grocery_and_Gourmet_Food
```

5. (optional) Run jupyter notebook in `data` folder to download and build new datasets, or prepare your own datasets according to [Guideline](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/data/README.md) in `data`

6. (optional) Implement your own models according to [Guideline](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/README.md) in `src`

## Arguments

The main arguments are listed below.

| Args            | Default   | Description                                                             |
| --------------- | --------- | ----------------------------------------------------------------------- |
| model_name      | 'BPRMF'   | The name of the model class.                                            |
| lr              | 1e-3      | Learning rate.                                                          |
| l2              | 0         | Weight decay in optimizer.                                              |
| test_all        | 0         | Wheter to rank all the items during evaluation.                         |
| metrics         | 'NDCG,HR' | The list of evaluation metrics (seperated by comma).                    |
| topk            | '5,10,20' | The list of K in evaluation metrics (seperated by comma).               |
| num_workers     | 5         | Number of processes when preparing batches.                             |
| batch_size      | 256       | Batch size during training.                                             |
| eval_batch_size | 256       | Batch size during inference.                                            |
| load            | 0         | Whether to load model checkpoint and continue to train.                 |
| train           | 1         | Wheter to perform model training.                                       |
| regenerate      | 0         | Wheter to regenerate intermediate files.                                |
| random_seed     | 0         | Random seed of everything.                                              |
| gpu             | '0'       | The visible GPU device (pass an empty string '' to only use CPU).       |
| buffer          | 1         | Whether to buffer batches for dev/test.                                 |
| history_max     | 20        | The maximum length of history for sequential models.                    |
| num_neg         | 1         | The number of negative items for each training instance.                |
| test_epoch      | -1        | Print test set metrics every test_epoch during training (-1: no print). |

## Models

We have implemented the following methods (still updating):

**General Recommender**

- [Bayesian personalized ranking from implicit feedback](https://arxiv.org/pdf/1205.2618.pdf?source=post_page) (BPRMF [UAI'09])
- [Neural Collaborative Filtering](https://arxiv.org/pdf/1708.05031.pdf?source=post_page---------------------------) (NeuMF [WWW'17])
- [Learning over Knowledge-Base Embeddings for Recommendation](https://arxiv.org/pdf/1803.06540.pdf) (CFKG [SIGIR'18])
- [LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation](https://dl.acm.org/doi/abs/10.1145/3397271.3401063?casa_token=mMzWDMq9WxQAAAAA%3AsUQEeXtBSLjctZa7qfyOO25nOBqdHWW8ukbjZUeOmcprZcmF3QBWKBtdICrMDidOy8MJ28n3Z1zy5g) (LightGCN [SIGIR'20])
- [Bootstrapping User and Item Representations for One-Class Collaborative Filtering](https://arxiv.org/pdf/2105.06323) (BUIR [SIGIR'21])
- [Towards Representation Alignment and Uniformity in Collaborative Filtering](https://arxiv.org/pdf/2206.12811.pdf) (DirectAU [KDD'22])

**Sequential Recommender**

- [Factorizing Personalized Markov Chains for Next-Basket Recommendation](https://dl.acm.org/doi/pdf/10.1145/1772690.1772773?casa_token=hhM2wEArOQEAAAAA:r_vhs7X8VE0rJ7FF5aZ4i-P-z1mSlBABdw5O9p0cuOahTOQ8D3FVyX6_d58sbQFiV1q1vdVHB-wKqw) (FPMC [WWW'10])
- [Session-based Recommendations with Recurrent Neural Networks](https://arxiv.org/pdf/1511.06939) (GRU4Rec [ICLR'16])
- [Neural Attentive Session-based Recommendation](https://arxiv.org/pdf/1711.04725.pdf) (NARM [CIKM'17])
- [Personalized Top-N Sequential Recommendation via Convolutional Sequence Embedding](https://arxiv.org/pdf/1809.07426) (Caser [WSDM'18])
- [Self-attentive Sequential Recommendation](https://arxiv.org/pdf/1808.09781.pdf) (SASRec [IEEE'18])
- [Modeling Item-specific Temporal Dynamics of Repeat Consumption for Recommender Systems](https://dl.acm.org/doi/pdf/10.1145/3308558.3313594) (SLRC [WWW'19])
- [Time Interval Aware Self-Attention for Sequential Recommendation](https://dl.acm.org/doi/pdf/10.1145/3336191.3371786) (TiSASRec [WSDM'20])
- [Make It a Chorus: Knowledge- and Time-aware Item Modeling for Sequential Recommendation](http://www.thuir.cn/group/~mzhang/publications/SIGIR2020Wangcy.pdf) (Chorus [SIGIR'20])
- [Controllable Multi-Interest Framework for Recommendation](https://dl.acm.org/doi/pdf/10.1145/3394486.3403344?casa_token=r35exDCLzSsAAAAA:hbdvRtwvH7LlbllHH7gITV_mpA5hYnAFXcpT2bW8MnbK7Gta50E60xNhC6KoQtY6AGOHaEVsK_GRVQ) (ComiRec [KDD'20])
- [Towards Dynamic User Intention: Temporal Evolutionary Effects of Item Relations in Sequential Recommendation](https://chenchongthu.github.io/files/TOIS-KDA-wcy.pdf) (KDA [TOIS'21])
- [Sequential Recommendation with Multiple Contrast Signals](https://dl.acm.org/doi/pdf/10.1145/3522673) (ContraRec [TOIS'22])
- [Target Interest Distillation for Multi-Interest Recommendation]() (TiMiRec [CIKM'22])

The table below lists the results of these models in `Grocery_and_Gourmet_Food` dataset (151.3k entries). Leave-one-out is applied to split data: the most recent interaction of each user for testing, the second recent item for validation, and the remaining items for training. We randomly sample 99 negative items for each test case to rank together with the ground-truth item (also support ranking over all the items with `--test_all 1`).

| Model                                                                                             | HR@5   | NDCG@5 | Time/iter | Sequential | Knowledge | Time-aware |
|:------------------------------------------------------------------------------------------------- |:------:|:------:|:---------:|:----------:|:---------:|:----------:|
| [MostPop](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/general/POP.py)            | 0.2065 | 0.1301 | -         |            |           |            |
| [BPRMF](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/general/BPR.py)              | 0.3549 | 0.2486 | 2.5s      |            |           |            |
| [NeuMF](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/general/NCF.py)              | 0.3237 | 0.2221 | 3.4s      |            |           |            |
| [LightGCN](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/general/LightGCN.py)      | 0.3705 | 0.2564 | 6.1s      |            |           |            |
| [BUIR](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/general/BUIR.py)              | 0.3701 | 0.2567 | 3.3s      |            |           |            |
| [DirectAU](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/general/DirectAU.py)      | 0.3911 | 0.2779 | 3.3s      |            |           |            |
| [FPMC](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/FPMC.py)           | 0.3594 | 0.2785 | 3.4s      | √          |           |            |
| [GRU4Rec](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/GRU4Rec.py)     | 0.3659 | 0.2614 | 4.9s      | √          |           |            |
| [NARM](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/NARM.py)           | 0.3650 | 0.2617 | 7.5s      | √          |           |            |
| [Caser](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/Caser.py)         | 0.3526 | 0.2499 | 7.8s      | √          |           |            |
| [SASRec](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/SASRec.py)       | 0.3917 | 0.2942 | 5.5s      | √          |           |            |
| [ComiRec](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/ComiRec.py)     | 0.3753 | 0.2675 | 4.5s      | √          |           |            |
| [TiMiRec+](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/TiMiRec.py)    | 0.4020 | 0.3016 | 8.8s      | √          |           |            |
| [ContraRec](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/ContraRec.py) | 0.4251 | 0.3285 | 5.6s      | √          |           |            |
| [TiSASRec](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/TiSASRec.py)   | 0.3949 | 0.2945 | 7.6s      | √          |           | √          |
| [CFKG](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/general/CFKG.py)              | 0.4199 | 0.2984 | 8.7s      |            | √         |            |
| [SLRC+](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/SLRCPlus.py)      | 0.4376 | 0.3263 | 4.3s      | √          | √         | √          |
| [Chorus](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/Chorus.py)       | 0.4668 | 0.3414 | 4.9s      | √          | √         | √          |
| [KDA](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/KDA.py)             | 0.5191 | 0.3901 | 9.9s      | √          | √         | √          |
| [ContraKDA](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/models/sequential/ContraKDA.py) | 0.5282 | 0.3992 | 13.6s     | √          | √         | √          |

For fair comparison, the embedding size is set to 64. We strive to tune all the other hyper-parameters to obtain the best performance for each model (may be not optimal now, which will be updated if better scores are achieved). Current commands are listed in [run.sh](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/run.sh).  We repeat each experiment 5 times with different random seeds and report the average score (see [exp.py](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0/src/exp.py)). All experiments are conducted with a single GTX-1080Ti GPU.

## Citation

**If you find ReChorus is helpful to your research, please cite either of the following papers. Thanks!**

```
@inproceedings{wang2020make,
  title={Make it a chorus: knowledge-and time-aware item modeling for sequential recommendation},
  author={Wang, Chenyang and Zhang, Min and Ma, Weizhi and Liu, Yiqun and Ma, Shaoping},
  booktitle={Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages={109--118},
  year={2020}
}
@article{王晨阳2021rechorus,
  title={ReChorus: 一个综合, 高效, 易扩展的轻量级推荐算法框架},
  author={王晨阳 and 任一 and 马为之 and 张敏 and 刘奕群 and 马少平},
  journal={软件学报},
  volume={33},
  number={4},
  pages={0--0},
  year={2021}
}
```

This is also our public implementation for the following papers (codes and datasets to reproduce the results can be found at corresponding branch):

- *Chenyang Wang, Min Zhang, Weizhi Ma, Yiqun Liu, and Shaoping Ma. [Make It a Chorus: Knowledge- and Time-aware Item Modeling for Sequential Recommendation](http://www.thuir.cn/group/~mzhang/publications/SIGIR2020Wangcy.pdf). In SIGIR'20.*

```bash
git clone -b SIGIR20 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Weizhi Ma, Min Zhang, Chong Chen, Yiqun Liu, and Shaoping Ma. [Towards Dynamic User Intention: Temporal Evolutionary Effects of Item Relations in Sequential Recommendation](https://chenchongthu.github.io/files/TOIS-KDA-wcy.pdf). In TOIS'21.*

```bash
git clone -b TOIS21 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Weizhi Ma, Chong, Chen, Min Zhang, Yiqun Liu, and Shaoping Ma. [Sequential Recommendation with Multiple Contrast Signals](https://dl.acm.org/doi/pdf/10.1145/3522673). In TOIS'22.*

```bash
git clone -b TOIS22 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Zhefan Wang, Yankai Liu, Yang Ge, Weizhi Ma, Min Zhang, Yiqun Liu, Junlan Feng, Chao Deng, and Shaoping Ma. [Target Interest Distillation for Multi-Interest Recommendation](https://dl.acm.org/doi/abs/10.1145/3511808.3557464). In CIKM'22.*

```bash
git clone -b CIKM22 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Yankai Liu, Yuanqing Yu, Weizhi Ma, Min Zhang, Yiqun Liu, Haitao Zeng, Junlan Feng and Chao Deng. [Two-sided Calibration for Quality-aware Responsible Recommendation](). In RecSys'23.*

```bash
git clone -b RecSys23 https://github.com/THUwangcy/ReChorus.git
```

## Contact

Chenyang Wang (THUwangcy@gmail.com)

<!-- MARKDOWN LINKS & IMAGES -->

<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

[contributors-shield]: https://img.shields.io/github/contributors/othneildrew/Best-README-Template.svg?style=flat-square
[contributors-url]: https://github.com/othneildrew/Best-README-Template/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/othneildrew/Best-README-Template.svg?style=flat-square
[forks-url]: https://github.com/othneildrew/Best-README-Template/network/members
[stars-shield]: https://img.shields.io/github/stars/othneildrew/Best-README-Template.svg?style=flat-square
[stars-url]: https://github.com/othneildrew/Best-README-Template/stargazers
[issues-shield]: https://img.shields.io/github/issues/othneildrew/Best-README-Template.svg?style=flat-square
[issues-url]: https://github.com/othneildrew/Best-README-Template/issues
[license-shield]: https://img.shields.io/github/license/othneildrew/Best-README-Template.svg?style=flat-square
[license-url]: https://github.com/othneildrew/Best-README-Template/blob/ReChorus1.0/LICENSE.txt
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=flat-square&logo=linkedin&colorB=555
[linkedin-url]: https://linkedin.com/in/othneildrew
[product-screenshot]: images/screenshot.png
