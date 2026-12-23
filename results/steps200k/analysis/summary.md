# Offline data quantity vs quality: halfcheetah

12 runs (12 finished). Scores are in D4RL-normalized score (0 = random, 100 = expert). **AUC** is the score averaged over the whole run, which rewards learning fast; **final** is the mean of the last 3 evaluations. ± is one standard error over seeds.

![scaling](scaling.png)

## All configurations

| quality | n_offline | seeds | auc_mean | auc_se | final_mean | final_se | auc_gain_vs_no_data | auc_gain_per_1k_transitions |
|---|---|---|---|---|---|---|---|---|
| expert | 100k | 3 | 56.30 | 1.09 | 83.66 | 9.74 | 12.31 | 0.12 |
| medium | 100k | 3 | 63.54 | 2.02 | 87.42 | 4.77 | 19.55 | 0.20 |
| none | 0 | 3 | 43.99 | 2.03 | 59.66 | 2.99 | 0.00 | – |
| simple | 100k | 3 | 61.38 | 0.33 | 74.06 | 0.87 | 17.39 | 0.17 |

## Q1: how much does each extra offline transition help?

Fit of AUC = a + b·log10(n). **b** is the gain from 10× more data; r² says how well a log curve describes it (diminishing returns per transition if it fits well).

| quality | a | b_per_decade | r2 |
|---|---|---|---|
| expert | – | – | – |
| medium | – | – | – |
| simple | – | – | – |

Gain from each step up in size (per 1k transitions and per 10× more data):

| quality | from_n | to_n | delta_auc | delta_auc_per_1k_transitions | delta_auc_per_decade |
|---|---|---|---|---|---|
| simple | 0 | 100k | 17.395 | 0.174 | – |
| medium | 0 | 100k | 19.552 | 0.196 | – |
| expert | 0 | 100k | 12.313 | 0.123 | – |

## Q2: how much data of each tier reaches the same result?

Offline transitions each tier needs to reach a given AUC, interpolated in log(n) between the sizes you ran (0 = reached without any offline data, – = not reached even with the largest size). The `*_per_expert_transition` columns are the exchange rate: how many transitions of that tier are worth one expert transition.

| target_auc | n_simple | n_medium | n_expert | simple_per_expert_transition | medium_per_expert_transition |
|---|---|---|---|---|---|
| 48.9 | 28.1k | 25k | 39.6967k | 0.708 | 0.63 |
| 53.8 | 56.2k | 50k | 79.3933k | 0.708 | 0.63 |
| 58.7 | 84.3k | 75k | – | – | – |
| 61.6 | – | 90k | – | – | – |

## Online steps until a score is first reached

| quality | n_offline | threshold | fraction_of_seeds_reaching | mean_steps_when_reached |
|---|---|---|---|---|
| expert | 100k | 43.71 | 1.00 | 48333.33 |
| expert | 100k | 65.57 | 1.00 | 75000.00 |
| medium | 100k | 43.71 | 1.00 | 50000.00 |
| medium | 100k | 65.57 | 1.00 | 61666.67 |
| none | 0 | 43.71 | 1.00 | 68333.33 |
| none | 0 | 65.57 | 0.00 | – |
| simple | 100k | 43.71 | 1.00 | 26666.67 |
| simple | 100k | 65.57 | 1.00 | 70000.00 |

![learning curves](learning_curves.png)

Caveats: these are short, cheap runs (see README), so absolute numbers sit below the paper's; compare configurations with each other. With 3 seeds, treat differences smaller than about two standard errors as noise.
