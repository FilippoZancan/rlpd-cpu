# Offline data quantity vs quality: halfcheetah

42 runs (42 finished). Scores are in D4RL-normalized score (0 = random, 100 = expert). **AUC** is the score averaged over the whole run, which rewards learning fast; **final** is the mean of the last 3 evaluations. ± is one standard error over seeds.

![scaling](scaling.png)

## All configurations

| quality | n_offline | seeds | auc_mean | auc_se | final_mean | final_se | auc_gain_vs_no_data | auc_gain_per_1k_transitions |
|---|---|---|---|---|---|---|---|---|
| expert | 1k | 3 | 19.49 | 4.36 | 34.44 | 8.57 | -13.71 | -13.71 |
| expert | 10k | 3 | 15.55 | 3.33 | 31.44 | 7.58 | -17.65 | -1.77 |
| expert | 100k | 3 | 38.26 | 0.92 | 52.78 | 2.47 | 5.05 | 0.05 |
| expert | 1M | 3 | 39.97 | 0.85 | 53.25 | 4.50 | 6.76 | 0.01 |
| medium | 1k | 3 | 21.51 | 3.84 | 34.44 | 5.54 | -11.70 | -11.70 |
| medium | 10k | 3 | 12.48 | 1.97 | 21.43 | 5.44 | -20.73 | -2.07 |
| medium | 100k | 3 | 42.77 | 1.67 | 72.76 | 9.27 | 9.57 | 0.10 |
| medium | 1M | 3 | 44.19 | 2.51 | 82.80 | 0.95 | 10.98 | 0.01 |
| none | 0 | 3 | 33.20 | 1.65 | 48.85 | 2.34 | 0.00 | – |
| simple | 1k | 3 | 29.97 | 0.59 | 46.53 | 1.40 | -3.24 | -3.24 |
| simple | 10k | 3 | 47.91 | 1.50 | 65.12 | 0.15 | 14.71 | 1.47 |
| simple | 100k | 3 | 51.26 | 0.42 | 67.95 | 0.51 | 18.06 | 0.18 |
| simple | 1M | 3 | 51.65 | 0.26 | 67.58 | 0.52 | 18.45 | 0.02 |
| simple+medium+expert | 300k | 3 | 36.92 | 1.31 | 69.43 | 1.72 | 3.72 | 0.01 |

## Q1: how much does each extra offline transition help?

Fit of AUC = a + b·log10(n). **b** is the gain from 10× more data; r² says how well a log curve describes it (diminishing returns per transition if it fits well).

| quality | a | b_per_decade | r2 |
|---|---|---|---|
| expert | -9.55 | 8.41 | 0.74 |
| medium | -14.02 | 9.83 | 0.65 |
| simple | 14.41 | 6.84 | 0.74 |
| simple+medium+expert | – | – | – |

Gain from each step up in size (per 1k transitions and per 10× more data):

| quality | from_n | to_n | delta_auc | delta_auc_per_1k_transitions | delta_auc_per_decade |
|---|---|---|---|---|---|
| simple | 0 | 1k | -3.236 | -3.236 | – |
| simple | 1k | 10k | 17.943 | 1.994 | 17.943 |
| simple | 10k | 100k | 3.355 | 0.037 | 3.355 |
| simple | 100k | 1M | 0.388 | 0.000 | 0.388 |
| medium | 0 | 1k | -11.698 | -11.698 | – |
| medium | 1k | 10k | -9.029 | -1.003 | -9.029 |
| medium | 10k | 100k | 30.292 | 0.337 | 30.292 |
| medium | 100k | 1M | 1.419 | 0.002 | 1.419 |
| expert | 0 | 1k | -13.713 | -13.713 | – |
| expert | 1k | 10k | -3.940 | -0.438 | -3.940 |
| expert | 10k | 100k | 22.705 | 0.252 | 22.705 |
| expert | 100k | 1M | 1.712 | 0.002 | 1.712 |
| simple+medium+expert | 0 | 300k | 3.720 | 0.012 | – |

## Q2: how much data of each tier reaches the same result?

Offline transitions each tier needs to reach a given AUC, interpolated in log(n) between the sizes you ran (0 = reached without any offline data, – = not reached even with the largest size). The `*_per_expert_transition` columns are the exchange rate: how many transitions of that tier are worth one expert transition.

| target_auc | n_simple | n_medium | n_expert | n_simple+medium+expert | simple_per_expert_transition | medium_per_expert_transition | simple+medium+expert_per_expert_transition |
|---|---|---|---|---|---|---|---|
| 37.8 | 2.73787k | 58.4878k | 94.7457k | – | 0.0289 | 0.617 | – |
| 42.4 | 4.9484k | 96.3794k | – | – | – | – | – |
| 47.0 | 8.94369k | – | – | – | – | – | – |
| 49.8 | 36.782k | – | – | – | – | – | – |

## Online steps until a score is first reached

| quality | n_offline | threshold | fraction_of_seeds_reaching | mean_steps_when_reached |
|---|---|---|---|---|
| expert | 1k | 41.40 | 0.67 | 92500.00 |
| expert | 1k | 62.10 | 0.00 | – |
| expert | 10k | 41.40 | 0.33 | 75000.00 |
| expert | 10k | 62.10 | 0.00 | – |
| expert | 100k | 41.40 | 1.00 | 45000.00 |
| expert | 100k | 62.10 | 1.00 | 70000.00 |
| expert | 1M | 41.40 | 1.00 | 45000.00 |
| expert | 1M | 62.10 | 1.00 | 70000.00 |
| medium | 1k | 41.40 | 0.33 | 75000.00 |
| medium | 1k | 62.10 | 0.00 | – |
| medium | 10k | 41.40 | 0.00 | – |
| medium | 10k | 62.10 | 0.00 | – |
| medium | 100k | 41.40 | 1.00 | 45000.00 |
| medium | 100k | 62.10 | 1.00 | 56666.67 |
| medium | 1M | 41.40 | 1.00 | 38333.33 |
| medium | 1M | 62.10 | 1.00 | 53333.33 |
| none | 0 | 41.40 | 1.00 | 61666.67 |
| none | 0 | 62.10 | 0.00 | – |
| simple | 1k | 41.40 | 1.00 | 78333.33 |
| simple | 1k | 62.10 | 0.00 | – |
| simple | 10k | 41.40 | 1.00 | 28333.33 |
| simple | 10k | 62.10 | 1.00 | 66666.67 |
| simple | 100k | 41.40 | 1.00 | 26666.67 |
| simple | 100k | 62.10 | 1.00 | 53333.33 |
| simple | 1M | 41.40 | 1.00 | 25000.00 |
| simple | 1M | 62.10 | 1.00 | 55000.00 |
| simple+medium+expert | 300k | 41.40 | 1.00 | 48333.33 |
| simple+medium+expert | 300k | 62.10 | 1.00 | 63333.33 |

![learning curves](learning_curves.png)

Caveats: these are short, cheap runs (see README), so absolute numbers sit below the paper's; compare configurations with each other. With 3 seeds, treat differences smaller than about two standard errors as noise.
