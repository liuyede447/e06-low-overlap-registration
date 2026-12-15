#!/bin/bash
# Usage: bash scripts/env.sh script.py [args]   (run inside WSL)
G=$RESEARCH_ROOT/05_code/third_party/GeoTransformer
export PYTHONPATH=$HOME/build/regscorer/site:$G:$G/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn:$RESEARCH_ROOT/06_experiments/2026-12-14_geotransformer-front/scripts
cd $RESEARCH_ROOT/06_experiments/2026-12-14_geotransformer-front
exec python "$@"
