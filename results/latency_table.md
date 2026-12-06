# Latency analysis (device=cuda, beams=1, quantized=False, direction=eng_Latn->bcl_North)

| Input tokens | N | Mean ms | P50 ms | P95 ms | ms / output token | Mean < 300 ms |
|---|---|---|---|---|---|---|
| 9-12 | 20 | 155.2 | 154.9 | 221.4 | 16.3 | yes |
| 13-16 | 20 | 180.2 | 182.7 | 269.5 | 16.9 | yes |
| 17-24 | 20 | 210.0 | 211.0 | 260.7 | 14.5 | yes |
