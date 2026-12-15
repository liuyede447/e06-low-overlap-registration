#!/bin/bash
# Waits for KITTI stage 1 to finish, then runs KITTI stage 2. Run inside WSL.
X=$RESEARCH_ROOT/experiments/geotransformer
until grep -q "^DONE" $X/results/gt_kitti.log; do sleep 20; done
cd $RESEARCH_ROOT/experiments/registration_evaluation
python $X/scripts/gt_kitti_e06.py > $X/results/gt_kitti_e06.log 2>&1
tail -1 $X/results/gt_kitti_e06.log
