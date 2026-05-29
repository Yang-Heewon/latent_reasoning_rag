# Bundled checkpoint

| Experiment | Path | Test metrics (CWQ) |
| --- | --- | --- |
| `cwq_dplus_r6i3_25x25` | `cwq_dplus_r6i3_25x25/best_checkpoint.pt` | Hit@1 0.578, F1 0.561 |

Single best LCR-Attn checkpoint for CWQ, used to reproduce the headline row
of Table 1 in the paper. Load with `python -m scripts.infer --dataset cwq`.

Model size: ~23.1 M trainable parameters (file size ~88 MB; the file also
stores the optimizer / training state).
