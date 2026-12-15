#!/bin/bash
set -e
cd ~/build/pydev
for d in *.deb; do dpkg -x "$d" root; done
ls root/usr/include/python3.12/Python.h root/usr/include/x86_64-linux-gnu/python3.12/pyconfig.h
export PATH=$HOME/venvs/pcr/bin:/usr/bin:/bin
bash $RESEARCH_ROOT/06_experiments/2026-12-14_geotransformer-front/scripts/env.sh scripts/build_ext.py
