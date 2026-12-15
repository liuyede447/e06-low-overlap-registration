"""Shared loader: the official GeoTransformer code with its official C++ extension built by build_ext.py."""
import importlib.util
import sys
import types
from pathlib import Path

_so = Path.home() / "build/geotransformer_ext/ext.so"
_spec = importlib.util.spec_from_file_location("geotransformer.ext", _so)
ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext)
sys.modules["geotransformer.ext"] = ext

# ipdb (debugging) and matplotlib (kernel plotting) are imported by the official code but never called on the inference path.
# KPConv kernel points are buffers that the released weights overwrite.
for _top, _subs in (("ipdb", ()), ("matplotlib", ("pyplot",))):
    if importlib.util.find_spec(_top) is None:
        sys.modules[_top] = types.ModuleType(_top)
        for _s in _subs:
            sys.modules[f"{_top}.{_s}"] = types.ModuleType(f"{_top}.{_s}")
