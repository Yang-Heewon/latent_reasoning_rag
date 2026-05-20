# Server Quickstart

## Clone and Install

```bash
git clone <YOUR_REPO_URL>
cd recurrent-latent-graph-reasoning
conda env create -f environment.yml
conda activate latent-kgqa
python scripts/check_environment.py
```

## Prepare Datasets

```bash
python scripts/reproduce.py prepare --dataset cwq
python scripts/reproduce.py prepare --dataset webqsp
```

## Quick Check With Bundled Checkpoint

```bash
python scripts/reproduce.py test-reference --experiment cwq_dplus_r6i3_25x25
```

## Start a New Training Run

```bash
python scripts/reproduce.py train --experiment cwq_dplus_r6i3_25x25 --seed 42
```

## Useful Controls

```bash
python scripts/reproduce.py train --experiment cwq_dplus_nolatent_r6i3_25x25 --seed 42
python scripts/reproduce.py train --experiment cwq_d_recurrent_r6i3_25x25 --seed 42
python scripts/reproduce.py train --experiment cwq_dplus_resetz_r6i3_25x25 --seed 42
```

## Resume/Inspect

```bash
python scripts/reproduce.py list
python scripts/reproduce.py train --experiment cwq_dplus_r6i3_25x25 --dry-run
python scripts/reproduce.py test-best --experiment cwq_dplus_r6i3_25x25 --metric dev_f1
```
