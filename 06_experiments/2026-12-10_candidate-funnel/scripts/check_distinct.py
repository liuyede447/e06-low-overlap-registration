"""distinct() must select the same poses as the frozen pose_nms_se3. Usage (WSL): python scripts/check_distinct.py"""
import sys
from pathlib import Path

import torch

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(H.parent / "2026-12-10_fofs-reg-fast"), str(H / "src")]
from method import distinct, pose, rotation
from src.geometry import pose_nms_se3

g = torch.Generator("cuda").manual_seed(0)
for n in (1, 2, 7, 8, 9, 500, 3999, 4000):
    c = torch.randn(60, 3, 3, device="cuda", generator=g)
    k = torch.randint(60, (n,), device="cuda", generator=g)
    T = pose(rotation(c[k] + 0.1 * torch.randn(n, 3, 3, device="cuda", generator=g)), k[:, None] * 0.05 + 0.1 * torch.randn(n, 3, device="cuda", generator=g))
    s = torch.rand(n, device="cuda", generator=g)
    for keep in (48, 384, 10 ** 6):
        assert torch.equal(distinct(T, s, keep), pose_nms_se3(T, s, max_keep=keep, rot_thresh_deg=10.0, trans_thresh=0.2, pre_topk=n)), (n, keep)
print("去重结果与原实现完全相同")
