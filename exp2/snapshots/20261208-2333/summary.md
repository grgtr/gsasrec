# Stage 2: summary of results

7 finished runs. Primary metric: test NDCG@10 (EMA weights, epoch chosen by smoothed EMA validation on all users).

## k = 4: test NDCG@10 per seed

| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bce | 1 | 0.1475 |  |  | 0.1475 | nan | 0.0556 | 0.2712 | 0.1478 | 0.1479 | 1572 | 1773 | 16.4 |
| gbce_t0.75 | 1 | 0.1643 |  |  | 0.1643 | nan | 0.0685 | 0.2904 | 0.1638 | 0.1645 | 2340 | 2541 | 23.4 |
| gbce_t1.0 | 1 | 0.1670 |  |  | 0.1670 | nan | 0.0762 | 0.2866 | 0.1582 | 0.1669 | 3432 | 3633 | 33.4 |
| ssm | 1 | 0.1472 |  |  | 0.1472 | nan | 0.0561 | 0.2709 | 0.1462 | 0.1449 | 1444 | 1645 | 15.3 |

## k = 16: test NDCG@10 per seed

| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bce | 1 | 0.1641 |  |  | 0.1641 | nan | 0.0699 | 0.2894 | 0.1620 | 0.1633 | 2060 | 2261 | 27.8 |
| gbce_t0.75 | 1 | 0.1725 |  |  | 0.1725 | nan | 0.0758 | 0.2990 | 0.1706 | 0.1712 | 2060 | 2261 | 27.9 |
| ssm | 1 | 0.1571 |  |  | 0.1571 | nan | 0.0614 | 0.2844 | 0.1564 | 0.1561 | 1292 | 1493 | 18.5 |

## Paired differences vs the matched baseline (same k, same seed)

Rule (PREREG): n>=3: IMPROVED if mean >= +0.007 and every seed > 0; WORSE symmetric; equivalent if |mean| < 0.003 and every |diff| < 0.007; n=2/n=1 are screening labels only.

| k | config | vs | seeds | diffs per seed | mean diff | label |
|---|---|---|---|---|---|---|
| 4 | gbce_t0.75 | bce | 1 | +0.0168 | +0.0168 | screen+ |
| 4 | gbce_t1.0 | bce | 1 | +0.0195 | +0.0195 | screen+ |
| 4 | ssm | bce | 1 | -0.0003 | -0.0003 | n=1, open |
| 4 | gbce_t0.75 | gbce_t1.0 | 1 | -0.0027 | -0.0027 | n=1, open |
| 16 | gbce_t0.75 | bce | 1 | +0.0084 | +0.0084 | screen+ |
| 16 | ssm | bce | 1 | -0.0070 | -0.0070 | screen- |

## A3: selection rules (test NDCG@10 of the model chosen by each rule), mean over runs

| rule | n runs | mean test NDCG@10 | mean regret vs best grid epoch (oracle) |
|---|---|---|---|
| stage-1 (raw, 512 users, every epoch) | 7 | 0.1579 | 0.0030 |
| primary (EMA, smoothed val on all users) | 7 | 0.1599 | 0.0009 |
| last epoch, EMA weights | 7 | 0.1593 | 0.0016 |
| last epoch, raw weights | 7 | 0.1586 | 0.0022 |
| raw, val_all (grid of diag epochs) | 7 | 0.1589 | 0.0019 |
| EMA, val_all (grid of diag epochs) | 7 | 0.1596 | 0.0012 |

## Calibration of the selected models (mean over seeds)

| k | config | sum sigma | sigma@10 / prec@10 | P_paper@10 / prec@10 | P_corr@10 / prec@10 | NLL (normalised) |
|---|---|---|---|---|---|---|
| 4 | bce | 194.42 | 35.18 | 1.97 | 2.32 | 6.229 |
| 4 | gbce_t0.75 | 88.95 | 28.66 | 1.66 | 1.95 | 6.058 |
| 4 | gbce_t1.0 | 1.07 | 0.97 | 0.97 | 1.05 | 5.950 |
| 4 | ssm | 1344.62 | 36.90 | nan | nan | 7.339 |
| 16 | bce | 87.40 | 28.76 | 1.68 | 1.97 | 6.071 |
| 16 | gbce_t0.75 | 35.56 | 18.82 | 1.32 | 1.51 | 5.953 |
| 16 | ssm | 1331.92 | 35.12 | nan | nan | 7.324 |
