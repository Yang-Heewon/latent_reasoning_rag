#!/usr/bin/env python3
"""Run inference for the LCR-Attn model on CWQ using the bundled checkpoint.

Reproduces the CWQ test-set numbers reported in Table 1 of the paper
(Hit@1 ~0.578 / F1 ~0.561) using paper/checkpoints/cwq_dplus_r6i3_25x25/best_checkpoint.pt.

Usage:
    python -m scripts.infer --dataset cwq
    python -m scripts.infer --dataset cwq --eval_limit 100   # quick sanity run
"""
import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trm_rag_style.config_utils import load_run_config
from trm_rag_style.run import enrich_paths, normalize_config_paths
from trm_rag_style.trm_pipeline import test as trm_test


DEFAULT_CKPT = "paper/checkpoints/cwq_dplus_r6i3_25x25/best_checkpoint.pt"

LCR_OVERRIDES = [
    "subgraph_reader_enabled=true",
    "subgraph_recursion_steps=6",
    "subgraph_rearev_num_ins=3",
    "subgraph_rearev_adapt_stages=2",
    "subgraph_rearev_latent_reasoning_enabled=true",
    "subgraph_rearev_latent_update_mode=attn",
    "subgraph_rearev_global_gate_enabled=true",
    "subgraph_rearev_logit_global_fusion_enabled=true",
    "subgraph_max_nodes=2048",
    "subgraph_max_edges=8192",
    "subgraph_add_reverse_edges=true",
    "subgraph_split_reverse_relations=true",
    "subgraph_direction_embedding_enabled=true",
    "hidden_size=512",
]


def main():
    ap = argparse.ArgumentParser(description="LCR-Attn inference on CWQ.")
    ap.add_argument("--dataset", default="cwq", choices=["cwq"],
                    help="Only CWQ is bundled in this release.")
    ap.add_argument("--ckpt", default=str(REPO_ROOT / DEFAULT_CKPT),
                    help="Path to checkpoint (.pt).")
    ap.add_argument("--eval_limit", type=int, default=-1,
                    help="Cap the number of evaluated examples (-1 = full test set).")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--override", nargs="*", default=[],
                    help="Optional 'key=value' overrides (e.g. eval_pred_topk=1).")
    args = ap.parse_args()

    ckpt = os.path.abspath(args.ckpt)
    if not os.path.exists(ckpt):
        raise SystemExit(f"checkpoint not found: {ckpt}")

    overrides = list(LCR_OVERRIDES) + [
        f"eval_limit={args.eval_limit}",
        f"batch_size={args.batch_size}",
    ] + list(args.override)

    cfg = load_run_config(
        config_dir=str(REPO_ROOT / "trm_rag_style" / "configs"),
        dataset=args.dataset,
        model_impl="trm_hier6",
        embedding_model="intfloat/multilingual-e5-large",
        ckpt=ckpt,
        overrides=overrides,
    )
    cfg["dataset"] = args.dataset
    cfg["model_impl"] = "trm_hier6"
    cfg = normalize_config_paths(cfg)
    cfg = enrich_paths(cfg)
    cfg = normalize_config_paths(cfg)
    cfg["ckpt"] = ckpt

    print(f"[infer] dataset={args.dataset} ckpt={ckpt}")
    print(f"[infer] eval_json={cfg.get('eval_json')}")
    trm_test.run(cfg)


if __name__ == "__main__":
    main()
