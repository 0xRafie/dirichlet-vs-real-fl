# GDRBench — rerun results

These files are outputs of the supplied GDRBench rerun (11 December 2026, UTC), not the original manuscript results. The executed notebook is [`notebooks/gdrbench.ipynb`](../../notebooks/gdrbench.ipynb). Its code cells match those in the previously supplied repository archive.

The rerun does not exactly reproduce the manuscript's Table VII. For alpha = 1.0, the mean selection regret in balanced-accuracy percentage points is:

| Absolute label budget | Manuscript | Rerun |
| ---: | ---: | ---: |
| 10 | 1.43 | 0.96 |
| 25 | 1.54 | 1.22 |
| 50 | 1.81 | 1.17 |
| 100 | 2.41 | 1.06 |
| 250 | 1.65 | 1.63 |
| 500 | 1.46 | 1.75 |

The reason for the discrepancy has not yet been established. Do not treat these files as the original results underlying the manuscript. CSV and figure contents are preserved as supplied; raw datasets, feature caches, and checkpoints are excluded.
