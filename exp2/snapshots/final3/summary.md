# Stage 2: summary of results

44 finished runs. Primary metric: test NDCG@10 (EMA weights, epoch chosen by smoothed EMA validation on all users).

## k = 4: test NDCG@10 per seed

| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bce | 2 | 0.1475 | 0.1472 |  | 0.1474 | 0.0002 | 0.0544 | 0.2726 | 0.1469 | 0.1473 | 1738 | 1939 | 17.9 |
| gbce_t0.75 | 3 | 0.1643 | 0.1611 | 0.1633 | 0.1629 | 0.0017 | 0.0680 | 0.2887 | 0.1618 | 0.1626 | 2091 | 2292 | 21.2 |
| gbce_t1.0 | 2 | 0.1670 | 0.1703 |  | 0.1687 | 0.0024 | 0.0760 | 0.2911 | 0.1593 | 0.1692 | 3690 | 3891 | 35.8 |
| ssm | 2 | 0.1472 | 0.1446 |  | 0.1459 | 0.0018 | 0.0551 | 0.2693 | 0.1434 | 0.1444 | 1372 | 1573 | 14.6 |
| ssm_mask | 1 | 0.1475 |  |  | 0.1475 | nan | 0.0579 | 0.2692 | 0.1444 | 0.1465 | 1160 | 1361 | 12.7 |
| gssm_t0.5 | 1 | 0.1531 |  |  | 0.1531 | nan | 0.0578 | 0.2776 | 0.1484 | 0.1547 | 1256 | 1457 | 13.4 |
| gssm_t1.0 | 1 | 0.1522 |  |  | 0.1522 | nan | 0.0589 | 0.2745 | 0.1520 | 0.1545 | 1304 | 1505 | 13.9 |
| gbce_beta0.1 | 2 | 0.1716 | 0.1650 |  | 0.1683 | 0.0046 | 0.0711 | 0.2944 | 0.1645 | 0.1683 | 2430 | 2631 | 24.4 |
| gbce_beta0.03 | 3 | 0.1734 | 0.1725 | 0.1691 | 0.1717 | 0.0023 | 0.0770 | 0.2949 | 0.1661 | 0.1719 | 2331 | 2532 | 23.4 |
| gbce_beta0.01 | 3 | 0.1728 | 0.1715 | 0.1699 | 0.1714 | 0.0015 | 0.0779 | 0.2944 | 0.1643 | 0.1718 | 2471 | 2672 | 24.7 |
| gbce_sched | 1 | 0.1736 |  |  | 0.1736 | nan | 0.0778 | 0.2972 | 0.1691 | 0.1721 | 3304 | 3505 | 32.6 |

## k = 16: test NDCG@10 per seed

| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bce | 2 | 0.1641 | 0.1600 |  | 0.1621 | 0.0029 | 0.0679 | 0.2868 | 0.1612 | 0.1626 | 2000 | 2201 | 27.0 |
| gbce_t0.75 | 3 | 0.1725 | 0.1724 | 0.1697 | 0.1715 | 0.0016 | 0.0762 | 0.2967 | 0.1677 | 0.1711 | 1864 | 2065 | 25.5 |
| gbce_t1.0 | 2 | 0.1731 | 0.1724 |  | 0.1728 | 0.0005 | 0.0781 | 0.2986 | 0.1697 | 0.1728 | 3402 | 3603 | 41.4 |
| ssm | 2 | 0.1571 | 0.1573 |  | 0.1572 | 0.0001 | 0.0622 | 0.2842 | 0.1561 | 0.1564 | 1340 | 1541 | 19.1 |
| ssm_mask | 1 | 0.1561 |  |  | 0.1561 | nan | 0.0604 | 0.2834 | 0.1560 | 0.1566 | 1408 | 1609 | 19.6 |
| gssm_t0.5 | 1 | 0.1704 |  |  | 0.1704 | nan | 0.0727 | 0.2980 | 0.1680 | 0.1709 | 1572 | 1773 | 21.8 |
| gssm_t1.0 | 1 | 0.1715 |  |  | 0.1715 | nan | 0.0740 | 0.2970 | 0.1712 | 0.1713 | 1532 | 1733 | 21.2 |
| gbce_beta0.1 | 1 | 0.1728 |  |  | 0.1728 | nan | 0.0773 | 0.2972 | 0.1727 | 0.1723 | 1996 | 2197 | 27.1 |
| gbce_beta0.03 | 3 | 0.1747 | 0.1754 | 0.1739 | 0.1747 | 0.0008 | 0.0788 | 0.3007 | 0.1711 | 0.1745 | 2567 | 2768 | 32.9 |
| gbce_beta0.01 | 1 | 0.1717 |  |  | 0.1717 | nan | 0.0750 | 0.2978 | 0.1681 | 0.1729 | 2864 | 3065 | 37.7 |
| gbce_sched | 1 | 0.1736 |  |  | 0.1736 | nan | 0.0772 | 0.2988 | 0.1729 | 0.1734 | 3176 | 3377 | 41.6 |

## k = 256: test NDCG@10 per seed

| config | seeds | s1 | s2 | s3 | mean | sd | Recall@1 (mean) | Recall@10 (mean) | stage-1 rule (mean) | last EMA (mean) | best epoch (mean) | epochs run (mean) | train min (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gbce_t0.75 | 2 | 0.1754 | 0.1770 |  | 0.1762 | 0.0012 | 0.0800 | 0.3009 | 0.1760 | 0.1760 | 2216 | 2417 | 32.5 |
| gbce_beta0.03 | 2 | 0.1762 | 0.1771 |  | 0.1767 | 0.0006 | 0.0806 | 0.3026 | 0.1735 | 0.1764 | 5170 | 5371 | 61.8 |
| gbce_t0.75_mask | 1 | 0.1765 |  |  | 0.1765 | nan | 0.0805 | 0.3015 | 0.1755 | 0.1771 | 1952 | 2153 | 28.6 |

## Paired differences vs the matched baseline (same k, same seed)

Rule (PREREG): n>=3: IMPROVED if mean >= +0.007 and every seed > 0; WORSE symmetric; equivalent if |mean| < 0.003 and every |diff| < 0.007; n=2/n=1 are screening labels only.

| k | config | vs | seeds | diffs per seed | mean diff | label |
|---|---|---|---|---|---|---|
| 4 | gbce_t0.75 | bce | 1,2 | +0.0168, +0.0139 | +0.0153 | indicative+ |
| 4 | gbce_t1.0 | bce | 1,2 | +0.0195, +0.0231 | +0.0213 | indicative+ |
| 4 | ssm | bce | 1,2 | -0.0003, -0.0026 | -0.0015 | n=2, open |
| 4 | ssm_mask | ssm | 1 | +0.0003 | +0.0003 | n=1, open |
| 4 | gssm_t0.5 | ssm | 1 | +0.0059 | +0.0059 | screen+ |
| 4 | gssm_t1.0 | ssm | 1 | +0.0050 | +0.0050 | screen+ |
| 4 | gbce_beta0.1 | gbce_t0.75 | 1,2 | +0.0073, +0.0039 | +0.0056 | n=2, open |
| 4 | gbce_beta0.03 | gbce_t0.75 | 1,2,3 | +0.0091, +0.0114, +0.0058 | +0.0088 | IMPROVED |
| 4 | gbce_beta0.01 | gbce_t0.75 | 1,2,3 | +0.0086, +0.0104, +0.0066 | +0.0085 | IMPROVED |
| 4 | gbce_sched | gbce_t1.0 | 1 | +0.0066 | +0.0066 | screen+ |
| 4 | gssm_t0.5 | gbce_t0.75 | 1 | -0.0112 | -0.0112 | screen- |
| 4 | gssm_t1.0 | gbce_t0.75 | 1 | -0.0121 | -0.0121 | screen- |
| 4 | ssm_mask | gbce_t0.75 | 1 | -0.0168 | -0.0168 | screen- |
| 4 | gbce_beta0.1 | gbce_t1.0 | 1,2 | +0.0046, -0.0053 | -0.0004 | n=2, open |
| 4 | gbce_beta0.03 | gbce_t1.0 | 1,2 | +0.0064, +0.0021 | +0.0043 | n=2, open |
| 4 | gbce_beta0.01 | gbce_t1.0 | 1,2 | +0.0058, +0.0012 | +0.0035 | n=2, open |
| 4 | gbce_t0.75 | gbce_t1.0 | 1,2 | -0.0027, -0.0093 | -0.0060 | n=2, open |
| 16 | gbce_t0.75 | bce | 1,2 | +0.0084, +0.0124 | +0.0104 | indicative+ |
| 16 | gbce_t1.0 | bce | 1,2 | +0.0090, +0.0124 | +0.0107 | indicative+ |
| 16 | ssm | bce | 1,2 | -0.0070, -0.0028 | -0.0049 | n=2, open |
| 16 | ssm_mask | ssm | 1 | -0.0010 | -0.0010 | n=1, open |
| 16 | gssm_t0.5 | ssm | 1 | +0.0133 | +0.0133 | screen+ |
| 16 | gssm_t1.0 | ssm | 1 | +0.0145 | +0.0145 | screen+ |
| 16 | gbce_beta0.1 | gbce_t0.75 | 1 | +0.0004 | +0.0004 | n=1, open |
| 16 | gbce_beta0.03 | gbce_t0.75 | 1,2,3 | +0.0022, +0.0030, +0.0042 | +0.0031 | undetermined |
| 16 | gbce_beta0.01 | gbce_t0.75 | 1 | -0.0007 | -0.0007 | n=1, open |
| 16 | gbce_sched | gbce_t1.0 | 1 | +0.0005 | +0.0005 | n=1, open |
| 16 | gssm_t0.5 | gbce_t0.75 | 1 | -0.0021 | -0.0021 | n=1, open |
| 16 | gssm_t1.0 | gbce_t0.75 | 1 | -0.0009 | -0.0009 | n=1, open |
| 16 | ssm_mask | gbce_t0.75 | 1 | -0.0163 | -0.0163 | screen- |
| 16 | gbce_beta0.1 | gbce_t1.0 | 1 | -0.0003 | -0.0003 | n=1, open |
| 16 | gbce_beta0.03 | gbce_t1.0 | 1,2 | +0.0015, +0.0030 | +0.0023 | n=2, open |
| 16 | gbce_beta0.01 | gbce_t1.0 | 1 | -0.0014 | -0.0014 | n=1, open |
| 16 | gbce_t0.75 | gbce_t1.0 | 1,2 | -0.0007, +0.0000 | -0.0003 | n=2, open |
| 256 | gbce_beta0.03 | gbce_t0.75 | 1,2 | +0.0008, +0.0001 | +0.0004 | n=2, open |
| 256 | gbce_t0.75_mask | gbce_t0.75 | 1 | +0.0011 | +0.0011 | n=1, open |

Seed-to-seed sd of the primary metric, pooled over 14 replicated configurations: 0.0020 (RMS), range 0.0001-0.0046.

## A3: selection rules (test NDCG@10 of the model chosen by each rule), mean over runs

| rule | n runs | mean test NDCG@10 | mean regret vs best grid epoch (oracle) |
|---|---|---|---|
| stage-1 (raw, 512 users, every epoch) | 44 | 0.1635 | 0.0040 |
| primary (EMA, smoothed val on all users) | 44 | 0.1665 | 0.0010 |
| last epoch, EMA weights | 44 | 0.1665 | 0.0010 |
| last epoch, raw weights | 44 | 0.1650 | 0.0025 |
| raw, val_all (grid of diag epochs) | 44 | 0.1652 | 0.0023 |
| EMA, val_all (grid of diag epochs) | 44 | 0.1664 | 0.0011 |

## Calibration of the selected models (mean over seeds)

| k | config | sum sigma | sigma@10 / prec@10 | P_paper@10 / prec@10 | P_corr@10 / prec@10 | NLL (normalised) |
|---|---|---|---|---|---|---|
| 4 | bce | 191.50 | 35.03 | 2.05 | 2.46 | 6.232 |
| 4 | gbce_t0.75 | 90.56 | 28.62 | 1.54 | 1.78 | 6.060 |
| 4 | gbce_t1.0 | 1.07 | 0.96 | 0.96 | 1.04 | 5.943 |
| 4 | ssm | 1331.68 | 37.11 | nan | nan | 7.329 |
| 4 | ssm_mask | 1363.53 | 37.11 | nan | nan | 7.347 |
| 4 | gssm_t0.5 | 1275.71 | 36.02 | nan | nan | 7.358 |
| 4 | gssm_t1.0 | 1249.15 | 36.43 | nan | nan | 7.464 |
| 4 | gbce_beta0.1 | 49.60 | 22.40 | 1.31 | 1.48 | 5.990 |
| 4 | gbce_beta0.03 | 20.44 | 13.12 | 1.18 | 1.32 | 5.955 |
| 4 | gbce_beta0.01 | 8.09 | 6.29 | 1.07 | 1.19 | 5.941 |
| 4 | gbce_sched | 1.09 | 1.00 | 1.00 | 1.10 | 5.930 |
| 16 | bce | 88.20 | 28.94 | 1.63 | 1.91 | 6.065 |
| 16 | gbce_t0.75 | 35.61 | 18.90 | 1.29 | 1.47 | 5.967 |
| 16 | gbce_t1.0 | 1.08 | 1.00 | 1.00 | 1.11 | 5.928 |
| 16 | ssm | 1316.59 | 35.15 | nan | nan | 7.316 |
| 16 | ssm_mask | 1324.50 | 35.24 | nan | nan | 7.322 |
| 16 | gssm_t0.5 | 1268.96 | 33.55 | nan | nan | 7.309 |
| 16 | gssm_t1.0 | 1258.14 | 33.66 | nan | nan | 7.337 |
| 16 | gbce_beta0.1 | 17.21 | 12.06 | 1.24 | 1.41 | 5.948 |
| 16 | gbce_beta0.03 | 6.18 | 5.23 | 1.13 | 1.28 | 5.936 |
| 16 | gbce_beta0.01 | 2.25 | 2.11 | 1.09 | 1.21 | 5.927 |
| 16 | gbce_sched | 1.08 | 1.07 | 1.07 | 1.19 | 5.936 |
| 256 | gbce_t0.75 | 4.13 | 3.69 | 1.12 | 1.27 | 5.919 |
| 256 | gbce_beta0.03 | 0.44 | 0.43 | 1.00 | 1.11 | 5.923 |
| 256 | gbce_t0.75_mask | 4.24 | 3.82 | 1.19 | 1.36 | 5.920 |
