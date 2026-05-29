# Latent Continuous Reasoning for Retrieval-Augmented KGQA

Reference implementation of **LCR-Attn**, the graph-native KGQA reasoner from
the CIKM 2026 submission *Latent Continuous Reasoning for Retrieval-Augmented
Knowledge Graph Question Answering*.

LCR augments a ReaRev-style recursive graph reasoner with a persistent
continuous latent state that is refreshed from the graph and reinjected at
three sites of each step — *instruction modulation*, *node-state gating*, and
*latent-aware scoring* — so reach and selectivity are preserved jointly across
hops.

## Repository layout

```
trm_unified/        core model + recursive graph reasoner (subgraph_reader.py),
                    data loading, e5 embedder, training/eval loop
trm_rag_style/      thin pipeline (preprocess / embed / train / test) +
                    CWQ + base + trm_hier6 configs
trm_agent/          minimal entrypoint shim (`python -m trm_agent.run ...`)
scripts/            check_environment.py, prepare_kgqa_data.py, infer.py
paper/checkpoints/  bundled best LCR-Attn checkpoint for CWQ
```

Only the CWQ headline configuration is bundled. The single checkpoint at
`paper/checkpoints/cwq_dplus_r6i3_25x25/best_checkpoint.pt` corresponds to the
LCR-Attn row of Table 1 (CWQ Hit@1 57.1 / F1 55.8 on the 3-seed average; this
particular checkpoint scores Hit@1 0.578 / F1 0.561 on the CWQ test split).

## 1. Environment

```bash
conda env create -f environment.yml
conda activate latent-kgqa
python scripts/check_environment.py
```

If you already have a CUDA-matching PyTorch:

```bash
pip install -r requirements.txt
```

## 2. Build CWQ data + embeddings (one-off)

The repo does **not** ship raw KG data or precomputed entity/relation
embeddings. Build them locally:

```bash
# 1) Pull CWQ from HuggingFace (rmanluo/RoG-cwq) and write the local layout
python scripts/prepare_kgqa_data.py --dataset cwq

# 2) Preprocess + compute e5 embeddings (entities / relations / queries)
python -m trm_agent.run --dataset cwq --stage preprocess
python -m trm_agent.run --dataset cwq --stage embed
```

Outputs land under (all gitignored):

```
data/CWQ/{train,dev,test}_split.jsonl, entities.txt, relations.txt
trm_agent/processed/cwq/{train,dev,test}.jsonl
trm_agent/emb/cwq_e5/{entity,relation}_embeddings.npy, query_{train,dev,test}.npy
```

## 3. Run inference with the bundled checkpoint

```bash
python -m scripts.infer --dataset cwq
```

Quick sanity check on 100 questions:

```bash
python -m scripts.infer --dataset cwq --eval_limit 100
```

The script loads `paper/checkpoints/cwq_dplus_r6i3_25x25/best_checkpoint.pt`,
runs the subgraph reader in LCR-Attn mode (`r=6`, `K=3`, `S=2` adapt stages,
attention latent update, global gating, logit fusion), and prints
`Hit@1 / F1 / Precision / Recall` over the CWQ test split.

## Reference

If you use this code, please cite the CIKM 2026 paper (anonymous during
review).
