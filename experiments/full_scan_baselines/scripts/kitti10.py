"""KITTI 10 m (554 pairs) as a Group, for checks only. Run directly: 200 official SC2-PCR hypotheses per pair by the unchanged sc2_200.py -> results/svc_raw/sc2_200/kitti10"""
import runpy
import sys
from pathlib import Path

import numpy as np

import inputs


class Ten:
    name = "kitti10"

    def __init__(self, *_):
        from kitti import Kitti
        self.K = Kitti()
        self.items = {k[1]: k for k in self.K.keys("10m")}

    def ids(self):
        return list(self.items)

    def get(self, k, **_):
        s, d, X, Y, G, _ = self.K.load(self.items[k])
        return dict(id=k, s=s, d=d, X=X, Y=Y, G=np.asarray(G, float), sub="10m", seed=int(k))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    inputs.Group, root = Ten, inputs.OUT / "svc_raw/sc2_200"
    real = inputs.save
    inputs.save = lambda p, **r: real(root / "kitti10" / p.name, **r)
    sys.argv = ["sc2_200.py", "kitti"]  # "kitti" selects the official KITTI configuration and metres
    runpy.run_path(str(here / "sc2_200.py"), run_name="__main__")
