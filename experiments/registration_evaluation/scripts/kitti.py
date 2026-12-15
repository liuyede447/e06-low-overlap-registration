"""KITTI pairs of the MAC++ archive, brought to the units of the indoor method.

The indoor method was frozen with a match tolerance of 0.1 m; the usual tolerance on KITTI is 0.6 m. Every length is therefore
divided by six and the axes are turned from (forward, left, up) to the camera order (right, down, forward). Nothing else changes.
"""
import io
import zipfile
from pathlib import Path

import numpy as np

ZIP = Path(__file__).resolve().parents[3] / "04_data/external/MAC++/kitti_1tok.zip"
SCALE = 6.0
AXES = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
SETS = {"10m": "kitti_10m_fpfh", "lc0": "kitti_lc_test_0_10", "lc1": "kitti_lc_test_10_20", "lc2": "kitti_lc_test_20_30"}


def pcd(b):
    head, body = b.split(b"DATA binary\n", 1)
    h = dict(x.split(" ", 1) for x in head.decode().splitlines() if x and x[0] != "#")
    assert h["FIELDS"] == "x y z" and h["TYPE"] == "F F F"
    return np.frombuffer(body, np.float32, 3 * int(h["POINTS"])).reshape(-1, 3)


class Kitti:
    def __init__(self):
        self.z = zipfile.ZipFile(ZIP)
        self.names = set(self.z.namelist())

    def keys(self, part):
        folder = SETS[part]
        ids = {n.split("/")[1] for n in self.names if n.startswith(folder + "/")}
        return [(folder, i) for i in sorted((i for i in ids if f"{folder}/{i}/fpfh@corr.txt" in self.names), key=int)]

    def load(self, key, raw=False):
        """Matched points s, d, the two clouds X, Y (0.3 m grid) and the true pose, all in method units."""
        p = "/".join(key) + "/"
        c, G = (np.loadtxt(io.BytesIO(self.z.read(p + f))) for f in ("fpfh@corr.txt", "fpfh@gtmat.txt"))
        f = lambda x: (x @ AXES.T / SCALE).astype(np.float32)
        H = np.eye(4)
        H[:3, :3], H[:3, 3] = AXES @ G[:3, :3] @ AXES.T, AXES @ G[:3, 3] / SCALE
        kind = "raw_{}.pcd" if raw else "{}_kpts.pcd"
        X, Y = (pcd(self.z.read(p + kind.format(v))) for v in ("src", "tgt"))
        return f(c[:, :3]), f(c[:, 3:]), f(X), f(Y), H, self.z.read(p + "fpfh@gtlabel.txt").split()


if __name__ == "__main__":
    from scipy.spatial import cKDTree
    K = Kitti()
    for part in SETS:
        ks = K.keys(part)
        for key in ks[:: len(ks) // 4][:4]:
            s, d, X, Y, G, lab = K.load(key)
            e = np.linalg.norm(s @ G[:3, :3].T + G[:3, 3] - d, axis=1)
            q = cKDTree(Y).query(X @ G[:3, :3].T + G[:3, 3])[0]
            print(part, len(ks), key[1], "matches", len(s), "inliers here", int((e < 0.1).sum()), "archive", sum(v == b"1" for v in lab), "points", len(X), "overlap at 0.1 unit", round(float((q < 0.1).mean()), 3), "extent", np.ptp(X, axis=0).round(1))
