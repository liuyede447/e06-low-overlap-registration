#!/bin/bash
# The single main run. Every step skips finished pairs, so the same command resumes after a stop.  run_all.sh svc | scvc | finish
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "$(date '+%F %T') start $1" >> $S/../results/run.log
case $1 in
svc) for g in v4 lo_fpfh lo_fcgf lo_predator lo_geotr kitti v4hi; do
  bash $S/env.sh sc2_200.py $g 2>&1 | grep DONE | tee -a $S/../results/run.log
  PROCS=3 bash $S/env.sh svc_run.py $g 2>&1 | grep "DONE\|Error" | tee -a $S/../results/run.log; done;;
scvc) for g in lo_fpfh lo_fcgf v4 kitti used_fpfh used_fcgf v4hi; do
  bash $S/env.sh scvc_run.py $g 2>&1 | grep "DONE\|Error" | tee -a $S/../results/run.log; done;;
finish) for g in v4 lo_fpfh lo_fcgf lo_predator lo_geotr kitti v4hi; do
  bash $S/env.sh refine_out.py $g 2>&1 | grep "DONE\|Error" | tee -a $S/../results/run.log; done
  bash $S/env.sh report.py | grep -v Warn;;
esac
echo "$(date '+%F %T') end $1" >> $S/../results/run.log
