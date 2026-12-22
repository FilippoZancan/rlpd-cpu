# Offline data quantity vs quality: halfcheetah

3 runs (3 finished). Scores are in D4RL-normalized score (0 = random, 100 = expert). **AUC** is the score averaged over the whole run, which rewards learning fast; **final** is the mean of the last 3 evaluations. ± is one standard error over seeds.

![scaling](scaling.png)

## All configurations

| quality | n_offline | seeds | auc_mean | auc_se | final_mean | final_se | auc_gain_vs_no_data | auc_gain_per_1k_transitions |
|---|---|---|---|---|---|---|---|---|
| medium | 10k | 3 | 12.46 | 0.84 | 23.04 | 7.30 | – | – |

## Q1: how much does each extra offline transition help?

Fit of AUC = a + b·log10(n). **b** is the gain from 10× more data; r² says how well a log curve describes it (diminishing returns per transition if it fits well).

| quality | a | b_per_decade | r2 |
|---|---|---|---|
| medium | – | – | – |

Gain from each step up in size (per 1k transitions and per 10× more data):

| quality | from_n | to_n | delta_auc | delta_auc_per_1k_transitions | delta_auc_per_decade |
|---|---|---|---|---|---|
| medium | 0 | 10k | – | – | – |

## Q2: how much data of each tier reaches the same result?

Offline transitions each tier needs to reach a given AUC, interpolated in log(n) between the sizes you ran (0 = reached without any offline data, – = not reached even with the largest size). The `*_per_expert_transition` columns are the exchange rate: how many transitions of that tier are worth one expert transition.

| target_auc | n_medium |
|---|---|
| 12.5 | 10k |
| 12.5 | 10k |
| 12.5 | 10k |
| 12.5 | 10k |

## Online steps until a score is first reached

| quality | n_offline | threshold | fraction_of_seeds_reaching | mean_steps_when_reached |
|---|---|---|---|---|
| medium | 10k | 11.52 | 1.00 | 25000.00 |
| medium | 10k | 17.28 | 1.00 | 58333.33 |

![learning curves](learning_curves.png)

Caveats: these are short, cheap runs (see README), so absolute numbers sit below the paper's; compare configurations with each other. With 3 seeds, treat differences smaller than about two standard errors as noise.
