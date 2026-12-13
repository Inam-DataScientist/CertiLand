#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest
python -m certiland shield
python -m certiland run --set experiment.name=main
python -m certiland run --set experiment.name=baselines --set "experiment.methods=[reward_shaping, lagrangian]"
for p in 0.1 0.3 0.4; do
  python -m certiland run --set world.wind_prob=$p --set experiment.name=wind_$p
done
python scripts/experiments.py logic noltl bounded mismatch dqn lambda bound robust
python scripts/case_studies.py
python scripts/tables.py results
