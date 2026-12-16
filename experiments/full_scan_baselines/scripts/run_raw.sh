#!/bin/bash
# addendum_kitti_raw.md: check, refinement, report, density. Finished pairs are skipped, so the same command resumes.
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROCS=6 bash $S/env.sh svc_raw.py kitti 2>&1 | grep "kitti\|Error" | tee -a $S/../results/run.log
bash $S/env.sh refine_raw.py 2>&1 | grep "DONE\|Error" | tee -a $S/../results/run.log
bash $S/env.sh report_raw.py 2>&1 | grep -v "Warn\|config.mode"
bash $S/env.sh density.py 2>&1 | grep "DONE\|Error" | tee -a $S/../results/run.log
echo "$(date '+%F %T') end raw" >> $S/../results/run.log
