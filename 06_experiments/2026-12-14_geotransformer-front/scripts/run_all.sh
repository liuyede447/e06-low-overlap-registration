#!/bin/bash
# Stage 1 (GeoTransformer only), then stage 2 (frozen E06 and all controls). Run inside WSL.
set -e
X=$RESEARCH_ROOT/06_experiments/2026-12-14_geotransformer-front
bash $X/scripts/env.sh scripts/gt_match.py run > $X/results/gt_match.log 2>&1
tail -1 $X/results/gt_match.log
cd $RESEARCH_ROOT/06_experiments/2026-12-11_registration-accept
python $X/scripts/gt_e06.py > $X/results/gt_e06.log 2>&1
tail -1 $X/results/gt_e06.log
