# Empirical Evaluation Matrix (held-out test set)

BLEU and chrF++ higher is better; TER lower is better.

| Direction | N | Metric | Zero-shot | LoRA | Δ (LoRA − zero-shot) |
|---|---|---|---|---|---|
| eng_Latn->bcl_North | 225 | BLEU | 5.06 | 34.24 | +29.17 |
| eng_Latn->bcl_North | 225 | chrF++ | 31.15 | 56.81 | +25.65 |
| eng_Latn->bcl_North | 225 | TER | 96.45 | 50.58 | -45.87 |
| eng_Latn->bcl_South | 225 | BLEU | 9.66 | 39.81 | +30.14 |
| eng_Latn->bcl_South | 225 | chrF++ | 35.36 | 59.64 | +24.27 |
| eng_Latn->bcl_South | 225 | TER | 86.17 | 45.73 | -40.44 |

**Macro-average over directions**

| Metric | Zero-shot | LoRA | Δ |
|---|---|---|---|
| BLEU | 7.36 | 37.02 | +29.66 |
| chrF++ | 33.26 | 58.22 | +24.96 |
| TER | 91.31 | 48.16 | -43.15 |

95% bootstrap CIs (200 resamples) are in benchmark_table.csv.
