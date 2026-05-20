# Bundled Checkpoints

This release includes the best attention-latent checkpoints for quick evaluation.

| Experiment | File | Size | SHA-256 |
| --- | --- | ---: | --- |
| `cwq_dplus_r6i3_25x25` | `cwq_dplus_r6i3_25x25/best_checkpoint.pt` | 92,366,069 bytes | `E687CA0032570E198186B90E281A8C975773746E8C0E650A98F4C1672693CEDD` |
| `webqsp_dplus_r6i3_35x35` | `webqsp_dplus_r6i3_35x35/best_checkpoint.pt` | 92,366,069 bytes | `647CA75AE78FA00A8AD1A4EC7D75AF4208BB3E862311FFDD4C7B74C6414A21C9` |

Evaluate after preparing data:

```bash
python scripts/reproduce.py test-reference --experiment cwq_dplus_r6i3_25x25
python scripts/reproduce.py test-reference --experiment webqsp_dplus_r6i3_35x35
```
