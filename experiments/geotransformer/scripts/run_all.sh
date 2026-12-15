#!/bin/bash
# Stage 1 (GeoTransformer only), then stage 2 (frozen E06 and all controls). Run inside WSL.
set -e
X=$RESEARCH_ROOT/experiments/geotransformer
bash $X/scripts/env.sh scripts/gt_match.py run > $X/results/gt_match.log 2>&1
tail -1 $X/results/gt_match.log
cd $RESEARCH_ROOT/experiments/registration_evaluation
python $X/scripts/gt_e06.py > $X/results/gt_e06.log 2>&1
tail -1 $X/results/gt_e06.log
