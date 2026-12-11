#!/usr/bin/env bash
# Reproduce every Fed-ISIC2019 table and figure of the paper (Tables III-V, Fig. 3).
# Finished chunks in results/fedisic are skipped, so with the committed results this only re-runs the analysis.
# For a run from scratch, point `results:` in configs/fedisic.yaml to an empty folder (about 2.5 h on a Kaggle CPU session).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/fedisic.yaml}
RESULTS=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['results'])")

[ -f cache/features.npz ] || python src/extract_features.py

mkdir -p logs
for fold in Barcelona Vienna Queensland New_York; do
  python src/run_experiment.py --config "$CONFIG" --fold "$fold" > "logs/$fold.log" 2>&1 &
done
wait

python src/analyze.py "$RESULTS"
python src/make_tables.py "$RESULTS" "$RESULTS/paper"
