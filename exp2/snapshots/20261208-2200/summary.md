# Stage 2: summary of results

2 finished runs. Primary metric: test NDCG@10 (EMA weights, epoch chosen by smoothed EMA validation on all users).

## k = 4: test NDCG@10 per seed

| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bce | 1 | 0.1475 |  |  | 0.1475 | nan | 0.0556 | 0.2712 | 0.1478 | 0.1479 | 1572 | 1773 | 16.4 |
| gbce_t0.75 | 1 | 0.1643 |  |  | 0.1643 | nan | 0.0685 | 0.2904 | 0.1638 | 0.1645 | 2340 | 2541 | 23.4 |

## Paired differences vs the matched baseline (same k, same seed)

Rule (PREREG): n>=3: IMPROVED if mean >= +0.007 and every seed > 0; WORSE symmetric; equivalent if |mean| < 0.003 and every |diff| < 0.007; n=2/n=1 are screening labels only.

| k | config | vs | seeds | diffs per seed | mean diff | label |
|---|---|---|---|---|---|---|
| 4 | gbce_t0.75 | bce | 1 | +0.0168 | +0.0168 | screen+ |

## A3: selection rules (test NDCG@10 of the model chosen by each rule), mean over runs

| rule | n runs | mean test NDCG@10 | mean regret vs best grid epoch (oracle) |
|---|---|---|---|
| stage-1 (raw, 512 users, every epoch) | 2 | 0.1558 | 0.0012 |
| primary (EMA, smoothed val on all users) | 2 | 0.1559 | 0.0010 |
| last epoch, EMA weights | 2 | 0.1562 | 0.0007 |
| last epoch, raw weights | 2 | 0.1551 | 0.0019 |
| raw, val_all (grid of diag epochs) | 2 | 0.1548 | 0.0022 |
| EMA, val_all (grid of diag epochs) | 2 | 0.1552 | 0.0018 |

## Calibration of the selected models (mean over seeds)

| k | config | sum sigma | sigma@10 / prec@10 | P_paper@10 / prec@10 | P_corr@10 / prec@10 | NLL (normalised) |
|---|---|---|---|---|---|---|
| 4 | bce | 194.42 | 35.18 | 1.97 | 2.32 | 6.229 |
| 4 | gbce_t0.75 | 88.95 | 28.66 | 1.66 | 1.95 | 6.058 |
