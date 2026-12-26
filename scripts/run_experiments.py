"""Run the paper-aligned seed-57 BiSim course experiments with ReChorus 1.0.

Run from the repository root:
    python scripts/run_experiments.py --group main --dry-run
    python scripts/run_experiments.py --group main
    python scripts/run_experiments.py --group ablation

The script calls the same ``src/main.py`` entry point as the commands in the
README.  Existing logs are overwritten.  A single NVIDIA GPU is assumed for
the main runs; use ``--dry-run`` to inspect the commands first.  The earlier
seed-0, mixed-budget exploratory results are kept under
``results/archive_seed0/`` and are not mixed into the final tables.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PYTHON = sys.executable


def common(model: str, dataset: str, tag: str) -> list[str]:
    return [
        PYTHON, "main.py", "--model_name", model, "--dataset", dataset,
        "--path", "../data/", "--gpu", "0", "--num_workers", "0",
        # Paper-aligned shared training settings (Sec. 4.2.1).
        "--batch_size", "64", "--eval_batch_size", "256",
        "--lr", "0.01", "--epoch", "6", "--early_stop", "6",
        "--num_neg", "1", "--random_seed", "57",
        # Course framework's sampled ranking protocol (1 positive + 99 negatives).
        "--topk", "5", "--metric", "HR,NDCG",
        "--log_file", f"../results/raw/{tag}.txt",
        "--model_path", f"../results/models/{tag}.pt",
    ]


MAIN = [
    # Target model, full MLP head.  L/P/K follow the paper's best setting for
    # its sparsest graph (Amazon-Book: L=2, P=3, K=256) for AG, and for its
    # dense Tmall graph (L=2, P=4, K=128) for ML1M.  No gradient clipping is
    # used: the rerun relies on the mathematically equivalent stable BPR loss.
    ("BiSim", "Grocery_and_Gourmet_Food",
     "BiSim_AG_MLP_L2_P3_K256_b64_lr0.01_s57",
     ["--epoch", "6", "--early_stop", "6", "--sim_l", "2", "--sim_p", "3",
      "--sim_k", "256", "--emb_size", "8", "--sim_head", "mlp", "--lr", "0.01"]),
    ("BiSim", "ml-1m",
     "BiSim_ML1M_MLP_L2_P4_K128_b64_lr0.01_s57",
     ["--epoch", "6", "--early_stop", "6", "--sim_l", "2", "--sim_p", "4",
      "--sim_k", "128", "--emb_size", "8", "--sim_head", "mlp", "--lr", "0.01"]),
    # General-model baselines from the ReChorus 1.0 model zoo.  Their
    # architectural sizes and small weight decays remain the framework's
    # official settings; the shared Adam/batch/epoch protocol is paper-aligned.
    ("BPRMF", "Grocery_and_Gourmet_Food",
     "BPRMF_AG_e64_b64_lr0.01_l2_1e-6_s57",
     ["--emb_size", "64", "--l2", "1e-6"]),
    ("NeuMF", "Grocery_and_Gourmet_Food",
     "NeuMF_AG_e64_layers64_b64_lr0.01_l2_1e-7_drop0.2_s57",
     ["--emb_size", "64", "--layers", "[64]", "--l2", "1e-7", "--dropout", "0.2"]),
    ("BPRMF", "ml-1m", "BPRMF_ML1M_e64_b64_lr0.01_l2_1e-6_s57",
     ["--emb_size", "64", "--l2", "1e-6"]),
    ("NeuMF", "ml-1m", "NeuMF_ML1M_e64_layers64_b64_lr0.01_l2_1e-7_drop0.2_s57",
     ["--emb_size", "64", "--layers", "[64]", "--l2", "1e-7", "--dropout", "0.2"]),
]


def bisim_ablation(tag: str, extra: list[str]) -> tuple[str, str, str, list[str]]:
    base = ["--sim_l", "2", "--sim_p", "3", "--sim_k", "256",
            "--emb_size", "8", "--sim_head", "mlp"]
    # Values at the end override the defaults above.
    return ("BiSim", "Grocery_and_Gourmet_Food", tag, base + extra)


ABLATION = [
    # First-order 2-way baseline (the starting point of the paper's Table 3).
    bisim_ablation("BiSim_AG_L1_P2_K256_b64_lr0.01_s57",
                   ["--sim_l", "1", "--sim_p", "2"]),
    # Group size at fixed L=2, K=256, MLP, seed/budget/lr.
    bisim_ablation("BiSim_AG_L2_P2_K256_b64_lr0.01_s57", ["--sim_p", "2"]),
    bisim_ablation("BiSim_AG_L2_P4_K256_b64_lr0.01_s57", ["--sim_p", "4"]),
    # Prediction head at fixed features.
    bisim_ablation("BiSim_AG_linear_L2_P3_K256_b64_lr0.01_s57",
                   ["--sim_head", "linear"]),
    # MLP width at fixed features.
    bisim_ablation("BiSim_AG_mlp_h16_L2_P3_K256_b64_lr0.01_s57",
                   ["--mlp_hidden", "[16]"]),
    # MinHash length at fixed L=2, P=4, MLP.
    bisim_ablation("BiSim_AG_L2_P4_K128_b64_lr0.01_s57",
                   ["--sim_p", "4", "--sim_k", "128"]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["main", "ablation", "all"], default="main")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    experiments = []
    if args.group in ("main", "all"):
        experiments.extend(MAIN)
    if args.group in ("ablation", "all"):
        experiments.extend(ABLATION)
    for model, dataset, tag, extra in experiments:
        command = common(model, dataset, tag) + extra
        print(f"\n[{tag}]")
        print(subprocess.list2cmdline(command))
        if not args.dry_run:
            subprocess.run(command, cwd=SRC, check=True)
    if not args.dry_run:
        print("\nAll selected runs finished. Refresh the table with:")
        print("  python scripts/summarize_results.py --write")


if __name__ == "__main__":
    main()
