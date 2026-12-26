"""Collect the selected metrics from ReChorus training logs.

Usage (from the repository root):
    python scripts/summarize_results.py
    python scripts/summarize_results.py --write

Only *completed* runs containing both ``Best Iter(dev)`` and
``Test After Training`` are included.  ``--write`` refreshes
``results/summary.csv`` and ``results/RESULTS.md``.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
META = ROOT / "results" / "run_metadata.csv"
BEST_RE = re.compile(r"Best Iter\(dev\)=\s*(\d+)\s+dev=\(([^)]*)\)")
TEST_RE = re.compile(r"Test After Training:\s*\(([^)]*)\)")
METRIC_RE = re.compile(r"(HR|NDCG)@(\d+):([0-9.eE+-]+)")


def metrics(text: str) -> dict[str, float]:
    return {f"{name}@{k}": float(value) for name, k, value in METRIC_RE.findall(text)}


def read_metadata() -> dict[str, dict[str, str]]:
    if not META.exists():
        return {}
    with META.open(encoding="utf-8-sig", newline="") as handle:
        return {row["run"]: row for row in csv.DictReader(handle)}


def collect() -> list[dict[str, object]]:
    metadata = read_metadata()
    rows = []
    for path in sorted(RAW.glob("*.txt")):
        if path.name.endswith(".stderr.txt"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        best, test = BEST_RE.search(text), TEST_RE.search(text)
        if not best or not test:
            continue
        dev_values = metrics(best.group(2))
        test_values = metrics(test.group(1))
        if not dev_values or not test_values:
            continue
        meta = metadata.get(path.stem, {})
        rows.append({
            "run": path.stem,
            "group": meta.get("group", "exploratory"),
            "dataset": meta.get("dataset", ""),
            "model": meta.get("model", path.stem.split("_")[0]),
            "best_epoch": int(best.group(1)),
            "dev_HR@5": dev_values.get("HR@5", ""),
            "dev_NDCG@5": dev_values.get("NDCG@5", ""),
            "test_HR@5": test_values.get("HR@5", ""),
            "test_NDCG@5": test_values.get("NDCG@5", ""),
            "details": meta.get("details", ""),
        })
    order = {"main": 0, "ablation": 1, "exploratory": 2}
    rows.sort(key=lambda row: (order.get(str(row["group"]), 9), row["dataset"], row["model"], row["run"]))
    return rows


def to_markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "# 实验结果汇总",
        "",
        "本表由 `scripts/summarize_results.py --write` 根据 `results/raw/` 中的完整训练日志生成。",
        "指标是 Amazon Grocery / MovieLens 1M 上 ReChorus 的 **HR@5 与 NDCG@5**（测试集，单个 seed=57）。",
        "最终主实验使用统一的论文式训练设置：Adam、lr=0.01、batch=64、最多 6 轮、每个正例 1 个负例。",
        "`dev` 是用于选择 best checkpoint 的验证集指标；`best_epoch` 为对应的轮次。",
        "",
        "| 组别 | 数据集 | 模型/配置 | best epoch | dev HR@5 | dev NDCG@5 | test HR@5 | test NDCG@5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {group} | {dataset} | {label} | {epoch} | {dh:.4f} | {dn:.4f} | {th:.4f} | {tn:.4f} |".format(
                group=row["group"], dataset=row["dataset"],
                label=row["details"] or row["model"], epoch=row["best_epoch"],
                dh=float(row["dev_HR@5"]), dn=float(row["dev_NDCG@5"]),
                th=float(row["test_HR@5"]), tn=float(row["test_NDCG@5"]),
            )
        )
    lines.extend([
        "",
        "## 说明",
        "",
        "- `main` 是最终对照：BiSim（两数据集均用论文的完整 MLP 头）与框架基线在同一 seed=57、"
        "同一批大小/学习率/轮数预算和同一 ReChorus 采样评测协议下比较。",
        "- `ablation` 是固定其余设置后改变 BiSim 的相似度阶数、组大小、MinHash 长度或预测头的消融；",
        "  它也使用 seed=57、Adam lr=0.01、batch=64 和 6 轮预算。",
        "- 基线保留 ReChorus 官方架构大小（emb=64 等）及很小的权重衰减（BPRMF 1e-6，NeuMF 1e-7），"
        "以隔离训练预算对齐的影响；不声称基线的每个细节都等于原论文。",
        "- 所有数字均为单种子实测值，未做多次重复，因此不应宣称统计显著性。",
        "- 评测是 ReChorus 采样协议（1 个正例 + 99 个负例）下的 HR@5/NDCG@5，不是论文的全排序 "
        "Recall/NDCG@20/40；因此只能比较方法在本统一设置下的表现，不能直接对照论文表格数值。",
        "- seed=0 的旧探索日志和原主表完整保存在 `results/archive_seed0/`，不参与本表聚合。",
        "- 详细运行配置见 `results/run_metadata.csv`；原始日志见 `results/raw/`。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="refresh results/summary.csv and RESULTS.md")
    args = parser.parse_args()
    rows = collect()
    for row in rows:
        print(
            f"{row['group']:11s} {row['dataset']:28s} {row['details'] or row['model']:42s} "
            f"epoch={row['best_epoch']:3d} test HR@5={float(row['test_HR@5']):.4f} "
            f"NDCG@5={float(row['test_NDCG@5']):.4f}"
        )
    if args.write:
        fields = ["run", "group", "dataset", "model", "best_epoch", "dev_HR@5", "dev_NDCG@5",
                  "test_HR@5", "test_NDCG@5", "details"]
        with (ROOT / "results" / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        (ROOT / "results" / "RESULTS.md").write_text(to_markdown(rows), encoding="utf-8")
        print(f"Wrote {len(rows)} completed runs to results/summary.csv and results/RESULTS.md")


if __name__ == "__main__":
    main()
