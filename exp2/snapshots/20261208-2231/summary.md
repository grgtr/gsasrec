# Stage 2: summary of results

4 finished runs. Primary metric: test NDCG@10 (EMA weights, epoch chosen by smoothed EMA validation on all users).

## k = 4: test NDCG@10 per seed

| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bce | 1 | 0.1475 |  |  | 0.1475 | nan | 0.0556 | 0.2712 | 0.1478 | 0.1479 | 1572 | 1773 | 16.4 |
| gbce_t0.75 | 1 | 0.1643 |  |  | 0.1643 | nan | 0.0685 | 0.2904 | 0.1638 | 0.1645 | 2340 | 2541 | 23.4 |
| gbce_t1.0 | 1 | 0.1670 |  |  | 0.1670 | nan | 0.0762 | 0.2866 | 0.1582 | 0.1669 | 3432 | 3633 | 33.4 |
| ssm | 1 | 0.1472 |  |  | 0.1472 | nan | 0.0561 | 0.2709 | 0.1462 | 0.1449 | 1444 | 1645 | 15.3 |

## Paired differences vs the matched baseline (same k, same seed)

Rule (PREREG): n>=3: IMPROVED if mean >= +0.007 and every seed > 0; WORSE symmetric; equivalent if |mean| < 0.003 and every |diff| < 0.007; n=2/n=1 are screening labels only.

| k | config | vs | seeds | diffs per seed | mean diff | label |
|---|---|---|---|---|---|---|
| 4 | gbce_t0.75 | bce | 1 | +0.0168 | +0.0168 | screen+ |
| 4 | gbce_t1.0 | bce | 1 | +0.0195 | +0.0195 | screen+ |
| 4 | ssm | bce | 1 | -0.0003 | -0.0003 | n=1, open |
| 4 | gbce_t0.75 | gbce_t1.0 | 1 | -0.0027 | -0.0027 | n=1, open |

## A3: selection rules (test NDCG@10 of the model chosen by each rule), mean over runs

| rule | n runs | mean test NDCG@10 | mean regret vs best grid epoch (oracle) |
|---|---|---|---|
| stage-1 (raw, 512 users, every epoch) | 4 | 0.1540 | 0.0036 |
| primary (EMA, smoothed val on all users) | 4 | 0.1565 | 0.0011 |
| last epoch, EMA weights | 4 | 0.1560 | 0.0016 |
| last epoch, raw weights | 4 | 0.1549 | 0.0027 |
| raw, val_all (grid of diag epochs) | 4 | 0.1556 | 0.0020 |
| EMA, val_all (grid of diag epochs) | 4 | 0.1562 | 0.0014 |

## Calibration of the selected models (mean over seeds)

| k | config | sum sigma | sigma@10 / prec@10 | P_paper@10 / prec@10 | P_corr@10 / prec@10 | NLL (normalised) |
|---|---|---|---|---|---|---|
| 4 | bce | 194.42 | 35.18 | 1.97 | 2.32 | 6.229 |
| 4 | gbce_t0.75 | 88.95 | 28.66 | 1.66 | 1.95 | 6.058 |
| 4 | gbce_t1.0 | 1.07 | 0.97 | 0.97 | 1.05 | 5.950 |
| 4 | ssm | 1344.62 | 36.90 | nan | nan | 7.339 |
