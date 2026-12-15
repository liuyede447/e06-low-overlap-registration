#!/bin/bash
# Continuation of run_locked.sh from the locked matching step (the first start stopped in the loader before any locked file was opened).
set -e
X=$RESEARCH_ROOT/06_experiments/2026-12-14_geotransformer-front
export PYTHONDONTWRITEBYTECODE=1
step() { echo "START $1 $(date +%T)"; }
mv $X/results/gt_locked_match.log $X/results/gt_locked_match_first_start.log
step locked_match; bash $X/scripts/env.sh scripts/gt_locked_match.py > $X/results/gt_locked_match.log 2>&1
step locked_e06; bash $X/scripts/env_e06.sh gt_locked_e06.py > $X/results/gt_locked_e06.log 2>&1
step report; bash $X/scripts/env_e06.sh gt_locked_report.py > $X/results/gt_locked_report.log 2>&1
echo "ALL DONE $(date +%T)"
