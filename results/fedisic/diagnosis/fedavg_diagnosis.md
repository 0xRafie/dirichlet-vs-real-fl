# FedAvg head diagnosis

Balanced accuracy (%) as `target institution / held-out Dirichlet client` (K = 10, alpha = 1).
Centralized logistic regression, all train -> all test: 60.9.

| fold | central LR | 25 rounds, lr 0.05, 2 ep | 25 rounds, lr 0.5, 2 ep | 100 rounds, lr 0.5, 2 ep | 100 rounds, lr 2.0, 2 ep | 200 rounds, lr 2.0, 5 ep |
|---|---|---|---|---|---|---|
| Barcelona | 37.9 / 63.4 | 19.0 / 14.5 | 30.6 / 44.7 | 33.5 / 44.9 | 36.6 / 49.2 | 36.2 / 50.3 |
| Vienna | 59.5 / 45.4 | 42.8 / 22.5 | 49.3 / 31.4 | 53.0 / 34.6 | 51.9 / 40.4 | 52.7 / 40.9 |
| Queensland | 38.1 / 66.9 | 22.2 / 26.8 | 30.5 / 36.7 | 32.0 / 37.2 | 32.4 / 43.9 | 32.5 / 44.5 |
| New_York | 42.9 / 60.6 | 45.5 / 26.3 | 51.6 / 49.5 | 51.6 / 50.9 | 51.1 / 51.0 | 53.0 / 51.2 |
