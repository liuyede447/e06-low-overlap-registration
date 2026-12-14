# Changes relative to upstream TurboReg

Upstream: https://github.com/Laka-3DV/TurboReg, commit 827025f (MIT, see LICENSE).

| File | Change | Effect on algorithm |
|---|---|---|
| `turboreg/src/turboreg.cpp` | `cliques_tensor` is created on `kpts_src.device()` instead of `torch::kCUDA` | None; lets the same code run on CPU or GPU |

Build (inside WSL, venv `~/venvs/pcr`):

```bash
cd turboreg_ext/bindings
EIGEN3_INCLUDE_DIR=./research/05_code/third_party/eigen-3.4.0 pip install --no-build-isolation .
```

Candidate methods (H1-H3) are added as new functions next to the upstream code; the upstream baseline path stays untouched so the baseline remains the published algorithm.
