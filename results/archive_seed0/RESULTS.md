# 实验结果汇总

本表由 `scripts/summarize_results.py --write` 根据 `results/raw/` 中的完整训练日志生成。
指标是 Amazon Grocery / MovieLens 1M 上 ReChorus 的 **HR@5 与 NDCG@5**（测试集，单个 seed=0）。
`dev` 是用于选择 best checkpoint 的验证集指标；`best_epoch` 为对应的轮次。

| 组别 | 数据集 | 模型/配置 | best epoch | dev HR@5 | dev NDCG@5 | test HR@5 | test NDCG@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| main | AG | BPRMF emb64 (official AG config) | 169 | 0.4301 | 0.3131 | 0.3547 | 0.2481 |
| main | AG | BiSim MLP L2 P3 K256 lr.01 | 6 | 0.3780 | 0.2711 | 0.3146 | 0.2134 |
| main | AG | NeuMF emb64 layers[64] (official AG config) | 39 | 0.3884 | 0.2775 | 0.3287 | 0.2247 |
| main | ML1M | BPRMF emb64 (30-epoch cap) | 30 | 0.5344 | 0.3696 | 0.5053 | 0.3496 |
| main | ML1M | BiSim Ours-Lin L2 P4 K128 lr.001 | 6 | 0.3949 | 0.2726 | 0.3785 | 0.2626 |
| main | ML1M | NeuMF emb64 layers[64] (30-epoch cap) | 26 | 0.5278 | 0.3633 | 0.4924 | 0.3402 |
| ablation | AG | BiSim L1 P2 K256 MLP | 6 | 0.3936 | 0.2763 | 0.3399 | 0.2234 |
| ablation | AG | BiSim L2 P2 K256 MLP | 1 | 0.3770 | 0.2665 | 0.3230 | 0.2164 |
| ablation | AG | BiSim L2 P3 K256 MLP | 1 | 0.3748 | 0.2649 | 0.3209 | 0.2156 |
| ablation | AG | BiSim L2 P4 K128 MLP | 1 | 0.3663 | 0.2594 | 0.3132 | 0.2094 |
| ablation | AG | BiSim L2 P4 K256 MLP | 1 | 0.3751 | 0.2647 | 0.3208 | 0.2160 |
| ablation | AG | BiSim L2 P3 K256 linear | 3 | 0.3775 | 0.2666 | 0.3220 | 0.2169 |
| ablation | AG | BiSim L2 P3 K256 MLP width 16 | 3 | 0.3769 | 0.2661 | 0.3216 | 0.2168 |

## 说明

- `main` 是最终对照：BiSim 与框架基线在相同数据和同一 ReChorus 评测协议下比较。
- `ablation` 是固定其余设置后改变 BiSim 的相似度阶数、组大小、MinHash 长度或预测头的消融；
  它用于本题分析，不应与单独调过学习率的 `main` 行直接混合排名。
- `exploratory` 是调参过程中保留的记录，不属于最终结论。
- 所有数字均为单种子实测值，未做多次重复，因此不应宣称统计显著性。
- 详细运行配置见 `results/run_metadata.csv`；原始日志见 `results/raw/`。
