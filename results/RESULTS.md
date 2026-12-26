# 实验结果汇总

本表由 `scripts/summarize_results.py --write` 根据 `results/raw/` 中的完整训练日志生成。
指标是 Amazon Grocery / MovieLens 1M 上 ReChorus 的 **HR@5 与 NDCG@5**（测试集，单个 seed=57）。
最终主实验使用统一的论文式训练设置：Adam、lr=0.01、batch=64、最多 6 轮、每个正例 1 个负例。
`dev` 是用于选择 best checkpoint 的验证集指标；`best_epoch` 为对应的轮次。

| 组别 | 数据集 | 模型/配置 | best epoch | dev HR@5 | dev NDCG@5 | test HR@5 | test NDCG@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| main | AG | BPRMF emb64 lr.01 b64 s57 | 6 | 0.2744 | 0.1931 | 0.2257 | 0.1539 |
| main | AG | BiSim MLP L2 P3 K256 lr.01 b64 s57 | 1 | 0.3808 | 0.2718 | 0.3192 | 0.2165 |
| main | AG | NeuMF emb64 layers[64] lr.01 b64 s57 | 2 | 0.2870 | 0.1966 | 0.2449 | 0.1658 |
| main | ML1M | BPRMF emb64 lr.01 b64 s57 | 5 | 0.3349 | 0.2190 | 0.3174 | 0.2057 |
| main | ML1M | BiSim MLP L2 P4 K128 lr.01 b64 s57 | 6 | 0.4717 | 0.3203 | 0.4404 | 0.2943 |
| main | ML1M | NeuMF emb64 layers[64] lr.01 b64 s57 | 6 | 0.4535 | 0.3069 | 0.4399 | 0.2915 |
| ablation | AG | BiSim L1 P2 K256 MLP lr.01 b64 s57 | 1 | 0.4066 | 0.2857 | 0.3463 | 0.2301 |
| ablation | AG | BiSim L2 P2 K256 MLP lr.01 b64 s57 | 1 | 0.3735 | 0.2668 | 0.3073 | 0.2091 |
| ablation | AG | BiSim L2 P4 K128 MLP lr.01 b64 s57 | 5 | 0.3733 | 0.2686 | 0.3129 | 0.2123 |
| ablation | AG | BiSim L2 P4 K256 MLP lr.01 b64 s57 | 4 | 0.3740 | 0.2696 | 0.3073 | 0.2107 |
| ablation | AG | BiSim L2 P3 K256 linear lr.01 b64 s57 | 4 | 0.3800 | 0.2696 | 0.3263 | 0.2193 |
| ablation | AG | BiSim L2 P3 K256 MLP width 16 lr.01 b64 s57 | 6 | 0.3748 | 0.2686 | 0.3084 | 0.2103 |

## 说明

- `main` 是最终对照：BiSim（两数据集均用论文的完整 MLP 头）与框架基线在同一 seed=57、同一批大小/学习率/轮数预算和同一 ReChorus 采样评测协议下比较。
- `ablation` 是固定其余设置后改变 BiSim 的相似度阶数、组大小、MinHash 长度或预测头的消融；
  它也使用 seed=57、Adam lr=0.01、batch=64 和 6 轮预算。
- 基线保留 ReChorus 官方架构大小（emb=64 等）及很小的权重衰减（BPRMF 1e-6，NeuMF 1e-7），以隔离训练预算对齐的影响；不声称基线的每个细节都等于原论文。
- 所有数字均为单种子实测值，未做多次重复，因此不应宣称统计显著性。
- 评测是 ReChorus 采样协议（1 个正例 + 99 个负例）下的 HR@5/NDCG@5，不是论文的全排序 Recall/NDCG@20/40；因此只能比较方法在本统一设置下的表现，不能直接对照论文表格数值。
- seed=0 的旧探索日志和原主表完整保存在 `results/archive_seed0/`，不参与本表聚合。
- 详细运行配置见 `results/run_metadata.csv`；原始日志见 `results/raw/`。
