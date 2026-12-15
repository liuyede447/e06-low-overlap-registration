"""The four standard test scenes that an earlier study has already used, with the FPFH and FCGF matches of the MAC++ archive. The other four scenes stay locked and are refused here."""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parents[3] / "04_data"
USED = ("7-scenes-redkitchen", "sun3d-home_md-home_md_scan9_2012_sep_30", "sun3d-hotel_umd-maryland_hotel3", "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika")
MAX_MATCHES = 5000


class Half:
    def __init__(self):
        self.m, self.c = zipfile.ZipFile(DATA / "external/MAC++/1tok_fcgf_fpfh.zip"), zipfile.ZipFile(DATA / "external/predator/data.zip")
        self.names, self.clouds = set(self.m.namelist()), {}

    def keys(self):
        """(benchmark, scene, first cloud, second cloud) of every pair that has both kinds of matches, in a fixed order."""
        out = []
        for bench, tail in (("3DLoMatch", "_3dlomatch"), ("3DMatch", "")):
            for s in USED:
                p = re.compile(re.escape(f"{bench}/all_fcgf/{s}{tail}/") + r"cloud_bin_(\d+)\+cloud_bin_(\d+)@corr_fcgf\.txt")
                k = sorted((int(g[1]), int(g[2])) for g in map(p.fullmatch, self.names) if g)
                assert all(f"{bench}/all_fpfh/{s}{tail}/cloud_bin_{a}+cloud_bin_{b}@corr.txt" in self.names for a, b in k)
                out += [(bench, s, a, b) for a, b in k]
        return out

    def cloud(self, scene, i):
        assert scene in USED, f"{scene} is locked"
        if (scene, i) not in self.clouds:
            if len(self.clouds) > 130:
                self.clouds.clear()
            x = torch.load(io.BytesIO(self.c.read(f"data/indoor/test/{scene}/cloud_bin_{i}.pth")), weights_only=False)
            self.clouds[scene, i] = torch.tensor(np.asarray(x), dtype=torch.float32)
        return self.clouds[scene, i]

    def matches(self, key, kind, seed, cap=MAX_MATCHES):
        """Matched points of the two clouds and the true pose first -> second."""
        bench, s, a, b = key
        assert s in USED, f"{s} is locked"
        end = "_fcgf.txt" if kind == "fcgf" else ".txt"
        stem = f"{bench}/all_{kind}/{s}{'_3dlomatch' if bench == '3DLoMatch' else ''}/cloud_bin_{a}+cloud_bin_{b}@"
        c = np.loadtxt(io.BytesIO(self.m.read(stem + "corr" + end)), ndmin=2)
        G = np.loadtxt(io.BytesIO(self.m.read(stem + "GTmat" + end)))
        assert c.shape[1] == 6 and G.shape == (4, 4)
        n = len(c)
        if cap and n > cap:
            c = c[np.sort(np.random.default_rng(1000 + seed).choice(n, cap, replace=False))]
        return c[:, :3].astype(np.float32), c[:, 3:].astype(np.float32), G, n
