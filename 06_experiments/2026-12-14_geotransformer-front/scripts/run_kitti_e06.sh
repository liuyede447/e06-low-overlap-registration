#!/bin/bash
# Waits for KITTI stage 1 to finish, then runs KITTI stage 2. Run inside WSL.
X=$RESEARCH_ROOT/06_experiments/2026-12-14_geotransformer-front
until grep -q "^DONE" $X/results/gt_kitti.log; do sleep 20; done
cd $RESEARCH_ROOT/06_experiments/2026-12-11_registration-accept
python $X/scripts/gt_kitti_e06.py > $X/results/gt_kitti_e06.log 2>&1
tail -1 $X/results/gt_kitti_e06.log
