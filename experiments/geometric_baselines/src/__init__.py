"""FOFS-Reg package: Fisher-Observable & Free-Space Physical Consensus for 3D Registration."""

from .fofs_reg import FOFSReg, FOFSConfig
from .baselines import (
    TurboRegOfficialOrTorch,
    TurboRegTorch,
    RANSACEstimator,
    SC2PCREstimator,
    SC2PCRPlusPlusEstimator,
    FlashRegSparse3CEstimator,
)

__all__ = [
    "FOFSReg",
    "FOFSConfig",
    "TurboRegOfficialOrTorch",
    "TurboRegTorch",
    "RANSACEstimator",
    "SC2PCREstimator",
    "SC2PCRPlusPlusEstimator",
    "FlashRegSparse3CEstimator",
]
