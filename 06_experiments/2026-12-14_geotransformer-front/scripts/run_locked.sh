#!/bin/bash
# Order of plan_locked.md: refined row on used scenes and KITTI, then the 905 locked pairs. Run inside WSL.
set -e
X=$RESEARCH_ROOT/06_experiments/2026-12-14_geotransformer-front
export PYTHONDONTWRITEBYTECODE=1
step() { echo "START $1 $(date +%T)"; }
step used_refine; bash $X/scripts/env_e06.sh gt_refine.py used > $X/results/gt_refine_used.log 2>&1
step kitti_refine; bash $X/scripts/env_e06.sh gt_refine.py kitti > $X/results/gt_refine_kitti.log 2>&1
step locked_match; bash $X/scripts/env.sh scripts/gt_locked_match.py > $X/results/gt_locked_match.log 2>&1
step locked_e06; bash $X/scripts/env_e06.sh gt_locked_e06.py > $X/results/gt_locked_e06.log 2>&1
step report; bash $X/scripts/env_e06.sh gt_locked_report.py > $X/results/gt_locked_report.log 2>&1
echo "ALL DONE $(date +%T)"
