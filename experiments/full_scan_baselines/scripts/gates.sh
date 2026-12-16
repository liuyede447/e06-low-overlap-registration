S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rm -rf $S/../results/gate
bash $S/env.sh scvc_run.py used_fpfh --every 10 --out gate 2>&1 | tail -1
bash $S/env.sh scvc_run.py used_fcgf --every 10 --out gate 2>&1 | tail -1
bash $S/env.sh scvc_run.py v4hi --every 20 --out gate 2>&1 | tail -1
bash $S/env.sh scvc_run.py kitti10 --repeats 1 --out gate 2>&1 | tail -1
