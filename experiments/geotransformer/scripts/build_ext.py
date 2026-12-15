"""Build GeoTransformer's official C++ extension (CPU sources only) into this experiment, without touching the third-party tree."""
import os
from pathlib import Path
from torch.utils.cpp_extension import load

G = Path(__file__).resolve().parents[3] / "05_code/third_party/GeoTransformer/geotransformer/extensions"
SRC = ["extra/cloud/cloud.cpp", "cpu/grid_subsampling/grid_subsampling.cpp", "cpu/grid_subsampling/grid_subsampling_cpu.cpp",
       "cpu/radius_neighbors/radius_neighbors.cpp", "cpu/radius_neighbors/radius_neighbors_cpu.cpp", "pybind.cpp"]
INC = Path.home() / "build/pydev/root/usr/include"
STUB = Path(__file__).resolve().parent / "stub"  # empty ATen/cuda/CUDAContext.h: common/torch_helper.h includes it but every source is CPU code and uses no CUDA symbol
OUT = Path.home() / "build/geotransformer_ext"
OUT.mkdir(parents=True, exist_ok=True)
ext = load(name="ext", sources=[str(G / s) for s in SRC], extra_include_paths=[str(STUB), str(INC), str(INC / "python3.12"), str(INC / "x86_64-linux-gnu/python3.12")],
           extra_cflags=["-O3"], build_directory=str(OUT), verbose=False)
print("built", ext.__file__, [n for n in dir(ext) if not n.startswith("_")])
