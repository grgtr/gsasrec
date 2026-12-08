### Fig. 1: sums of predicted probabilities (paper: SASRec 338.03, SASRec-SSM 152.3, BERT4Rec 1.0, gSASRec 1.06)

| model | probability type | sum of probabilities over all items (user 963) | top-1 probability |
|---|---|---|---|
| SASRec (BCE, 1 neg) | sigmoid | 355.52 | 0.987 |
| SASRec-SSM (16 neg) | ssm | 344.11 | 0.991 |
| gSASRec (256 neg, t=0.75) | sigmoid | 3.57 | 0.072 |
| gSASRec (256 neg, t=1.0) | sigmoid | 0.94 | 0.028 |
| SASRec-Softmax (no sampling) | softmax | 1.00 | 0.021 |

### Fig. 2: precision vs predicted probability (K = 1, 10, 100)

| model | K | mean precision@K | mean predicted prob@K | theoretical prob (Thm 5.1) |
|---|---|---|---|---|
| gSASRec (n=128, t=0.5) | 1 | 0.0762 | 0.4539 | 0.5329 |
| gSASRec (n=128, t=0.5) | 10 | 0.0295 | 0.2665 | 0.2959 |
| gSASRec (n=128, t=0.5) | 100 | 0.0066 | 0.0696 | 0.0847 |
| gSASRec (n=256, t=1.0) | 1 | 0.0733 | 0.0643 | 0.0733 |
| gSASRec (n=256, t=1.0) | 10 | 0.0290 | 0.0275 | 0.0290 |
| gSASRec (n=256, t=1.0) | 100 | 0.0066 | 0.0062 | 0.0066 |
| SASRec | 1 | 0.0447 | 0.9935 | 0.9938 |
| SASRec | 10 | 0.0238 | 0.9866 | 0.9881 |
| SASRec | 100 | 0.0065 | 0.9192 | 0.9570 |
