### Table 3 (ML-1M)

| Model | Setting | Recall@1 | Recall@10 | NDCG@10 | NDCG@10 95% CI (bootstrap) | train min (to best / total) | paper R@1 / R@10 / NDCG@10 / min |
|---|---|---|---|---|---|---|---|
| Popularity | Unsampled / baseline | 0.0058 | 0.0369 | 0.0180 | [0.0153, 0.0207] | 0.0 | 0.005 / 0.036 / 0.017 / 0.0 |
| MF-BPR | Baseline | 0.0089 | 0.0664 | 0.0326 | [0.0293, 0.0361] | 0.2 | 0.010 / 0.075 / 0.037 / 0.1 |
| SASRec-Softmax | Unsampled | 0.0780 | 0.2977 | 0.1734 | [0.1662, 0.1808] | 5.8 / 7.4 | 0.073 / 0.293 / 0.169 / 9 |
| SASRec | Sampled (1 neg, BCE) | 0.0445 | 0.2377 | 0.1258 | [0.1199, 0.1324] | 6.9 / 8.4 | 0.046 / 0.247 / 0.131 / 13 |
| gSASRec | Sampled (256 neg, gBCE, t=0.75) | 0.0772 | 0.3017 | 0.1741 | [0.1666, 0.1815] | 18.7 / 21.0 | 0.082 / 0.300 / 0.176 / 23 |
| BERT4Rec | not reproduced (decision: SASRec-family only) | | | | | | 0.058 / 0.294 / 0.161 / 86 |

### Significance of differences (paired t-test over the 6040 test users, NDCG@10)

- SASRec-Softmax vs SASRec: p = 5.89e-59
- gSASRec vs SASRec: p = 3.84e-58
- gSASRec vs SASRec-Softmax: p = 6.59e-01

### Table 2 (SASRec row, NDCG@10)

1 negative + BCE: 0.1258 -> no sampling + Softmax: 0.1734 (+37.8%); paper: 0.131 -> 0.169 (+29.0%)

### Table 4 (ML-1M, comparison with literature; values of other models are quoted from the paper)

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| DuoRec | 0.294 | 0.168 |
| ALBERT4Rec | 0.300 | 0.165 |
| CBiT | 0.301 | 0.169 |
| gSASRec (paper) | 0.300 | 0.176 |
| gSASRec (this reproduction) | 0.302 | 0.174 |
