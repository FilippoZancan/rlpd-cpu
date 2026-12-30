# How much of each batch should be offline data?

39 runs, 100,000 online steps each, in normalized score. **AUC** is the score averaged over the run, **final** the mean of the last 3 evaluations, ± is one standard error.

![shares](shares.png)

| quality | n_offline | offline_share | seeds | auc_mean | auc_se | final_mean | final_se | auc_diff_vs_50 | auc_diff_se | final_diff_vs_50 | final_diff_se | seeds_better_than_50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium | 10k | 10% | 3 | 23.9 | 3.0 | 50.2 | 8.8 | 11.4 | 3.6 | 28.8 | 8.2 | 3 |
| medium | 10k | 30% | 3 | 16.7 | 1.9 | 31.5 | 6.3 | 4.3 | 3.6 | 10.1 | 10.5 | 2 |
| medium | 10k | 50% | 3 | 12.5 | 2.0 | 21.4 | 5.4 | – | – | – | – | – |
| medium | 10k | 70% | 3 | 9.9 | 0.2 | 14.4 | 0.4 | -2.6 | 1.9 | -7.0 | 5.3 | 1 |
| medium | 100k | 30% | 3 | 42.3 | 2.1 | 76.2 | 1.6 | -0.5 | 3.7 | 3.4 | 8.6 | 1 |
| medium | 100k | 50% | 3 | 42.8 | 1.7 | 72.8 | 9.3 | – | – | – | – | – |
| medium | 100k | 70% | 3 | 44.5 | 1.5 | 72.8 | 4.0 | 1.7 | 1.0 | 0.0 | 13.0 | 2 |
| simple | 10k | 30% | 3 | 48.8 | 0.3 | 65.2 | 1.0 | 0.9 | 1.2 | 0.1 | 1.1 | 2 |
| simple | 10k | 50% | 3 | 47.9 | 1.5 | 65.1 | 0.2 | – | – | – | – | – |
| simple | 10k | 70% | 3 | 21.2 | 6.4 | 18.9 | 10.4 | -26.7 | 7.9 | -46.2 | 10.4 | 0 |
| simple | 100k | 30% | 3 | 52.2 | 0.4 | 68.2 | 0.7 | 1.0 | 0.5 | 0.2 | 1.1 | 3 |
| simple | 100k | 50% | 3 | 51.3 | 0.4 | 67.9 | 0.5 | – | – | – | – | – |
| simple | 100k | 70% | 3 | 49.4 | 0.9 | 65.4 | 0.4 | -1.8 | 1.1 | -2.5 | 0.5 | 1 |

No offline data: AUC 33.2 ± 1.6, final 48.9 ± 2.3.

The `diff_vs_50` columns compare each run with the 50% run of the same seed. With 3 seeds, treat a difference below about two standard errors as noise.

![learning curves](learning_curves.png)
