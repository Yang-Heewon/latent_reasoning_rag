# Recurrent Latent Graph Reasoning for KGQA

This repository is a training-ready release for the latent graph reasoning experiments used in the AACL-IJCNLP paper draft.

It includes:

- latent KGQA training/evaluation code
- paper-facing reproduction commands
- conda environment file
- best attention-latent checkpoints for CWQ and WebQSP

Large raw datasets and generated embeddings are not stored in git. The `prepare` command builds the expected local data layout.

## 1. Create the Conda Environment

```bash
git clone <YOUR_REPO_URL>
cd recurrent-latent-graph-reasoning

conda env create -f environment.yml
conda activate latent-kgqa
python scripts/check_environment.py
```

If your server already has CUDA-specific PyTorch installed, use:

```bash
conda create -n latent-kgqa python=3.10 -y
conda activate latent-kgqa
pip install -r requirements.txt
python scripts/check_environment.py
```

## 2. Prepare Data

```bash
python scripts/reproduce.py prepare --dataset cwq
python scripts/reproduce.py prepare --dataset webqsp
```

The prepare step downloads/builds the local KGQA files and embeddings expected by the training scripts. Generated files are written under ignored directories such as `data/`, `trm_agent/processed/`, and `trm_agent/emb/`.

## 3. Evaluate Bundled Best Checkpoints

```bash
python scripts/reproduce.py test-reference --experiment cwq_dplus_r6i3_25x25
python scripts/reproduce.py test-reference --experiment webqsp_dplus_r6i3_35x35
```

Bundled checkpoints:

| Experiment | Checkpoint | Expected test metrics |
| --- | --- | --- |
| `cwq_dplus_r6i3_25x25` | `paper/checkpoints/cwq_dplus_r6i3_25x25/best_checkpoint.pt` | Hit@1 0.5783, F1 0.5607 |
| `webqsp_dplus_r6i3_35x35` | `paper/checkpoints/webqsp_dplus_r6i3_35x35/best_checkpoint.pt` | Hit@1 0.7414, F1 0.6955 |

## 4. Train More Runs

Main attention-latent model:

```bash
python scripts/reproduce.py train --experiment cwq_dplus_r6i3_25x25 --seed 42
python scripts/reproduce.py train --experiment webqsp_dplus_r6i3_35x35 --seed 42
```

Reviewer/control experiments:

```bash
python scripts/reproduce.py train --experiment cwq_dplus_nolatent_r6i3_25x25 --seed 42
python scripts/reproduce.py train --experiment cwq_d_recurrent_r6i3_25x25 --seed 42
python scripts/reproduce.py train --experiment cwq_dplus_resetz_r6i3_25x25 --seed 42
python scripts/reproduce.py train --experiment cwq_dplus_wide_nolatent_r6i3_25x25 --seed 42
```

Multi-seed suite:

```bash
python scripts/reproduce.py suite --suite cwq_attribution --seeds 19960626,42,7
python scripts/reproduce.py suite --suite cwq_persistence --seeds 19960626,42,7
python scripts/summarize_suite.py --contains seed
```

## 5. GPU Check

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The reference runs were designed for a single GPU workflow. If memory is tight, reduce batch size through the launcher overrides or use the named reproduction defaults first.

## Notes for Public GitHub

- W&B defaults are offline/anonymous in the reproduction entrypoint.
- Do not commit generated `data/`, `logs/`, `wandb/`, embeddings, or extra checkpoints.
- The bundled `.pt` checkpoints are each about 92 MB, below GitHub's hard 100 MB single-file limit but large enough to trigger GitHub warnings.
