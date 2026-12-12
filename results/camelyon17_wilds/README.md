# Camelyon17-WILDS — experimental results

This directory contains the supplied experiment outputs for Camelyon17-WILDS. The executed notebook is [notebooks/camelyon17_wilds.ipynb](../../notebooks/camelyon17_wilds.ipynb).

## Files

- `raw_jalur_A_dirichlet_simulation.csv`: synthetic Dirichlet benchmark scores.
- `raw_jalur_B_real_institution.csv`: real held-out hospital scores.
- `table_*.csv`: decision, summary, ranking, reliability, and crossover tables.
- `Fig*.png` and `Fig*.pdf`: experiment visualizations.

## Consistency with the manuscript

The supplied mean selection regret values at alpha = 1.0 match the manuscript's Table VII to the reported precision, for all six absolute budgets (4.63, 4.71, 4.57, 4.56, 6.57, 6.20 percentage points) and all three proportional budgets (6.52, 6.73, 8.48). The crossover table also matches the reported four out of five mismatches at alpha = 1.0 and 16 out of 20 across the alpha grid.

The executed notebook's code cells match those in the supplied repository archive. This is a static consistency check, not an independent rerun or a verification of every manuscript result. The notebook, CSVs, and figures are preserved as supplied; checkpoints and feature caches are not included.
