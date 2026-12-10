#!/usr/bin/env bash
# Reproduce every number of the issue #6 sizing report. Run from the repo root with the
# track venv active; outputs go to artifacts/ (git-ignored).
set -euo pipefail

python -m bots.mccfr.scripts.small_games --game kuhn --solver es_mccfr --iters 20000 --seed 0 --eval-every 1000
python -m bots.mccfr.scripts.small_games --game kuhn --solver cfr --iters 20000 --eval-every 1000
python -m bots.mccfr.scripts.small_games --game kuhn --solver dcfr --iters 2000 --eval-every 100
for s in 0 1 2; do python -m bots.mccfr.scripts.small_games --game leduc --solver es_mccfr --iters 1000000 --seed $s --eval-every 20000; done
python -m bots.mccfr.scripts.small_games --game leduc --solver dcfr --iters 300 --eval-every 10
python -m bots.mccfr.scripts.leduc_target
python -m bots.mccfr.scripts.count_infosets --buckets 169,100,50,30 --max-raises 2
python -m bots.mccfr.scripts.count_infosets --buckets 169,100,50,15 --max-raises 2
python -m bots.mccfr.scripts.count_infosets --buckets 169,100,25,15 --max-raises 2
python -m bots.mccfr.scripts.count_infosets --buckets 169,50,25,15 --max-raises 2
python -m bots.mccfr.scripts.count_infosets --buckets 169,50,25,15 --max-raises 2,2,2,1
python -m bots.mccfr.scripts.count_infosets --buckets 169,100,50,30 --max-raises none
python -m bots.mccfr.scripts.count_infosets --buckets 169,100,50,30 --max-raises none --openspiel-compat --out artifacts/sizing/infosets_uncapped_openspiel_compat.json
python -m bots.mccfr.scripts.time_per_iter --iters 10000 --warmup 1000 --seed 0
python -m bots.mccfr.scripts.bucket_cost --deals 300 --mc-samples 1000 --seed 0
python -m bots.mccfr.scripts.memory --iters 3000 --seed 0 --infosets-json artifacts/sizing/infosets_169-100-50-30_r2-2-2-2_s200.json
python -m bots.mccfr.scripts.sizing_report
