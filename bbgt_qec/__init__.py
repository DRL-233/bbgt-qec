"""BBGT-QEC: [[120, 8, 3]] Chiral Double-Cover (2 x A_5 = I*) QEC Engine, TTB3-Bridge & PennyLane Backend."""

from .engine import (
    BBGTUnifiedQEC,
    DeterministicInstantonPredictor,
    TTB3BridgeCodec,
    generate_binary_icosahedral_group,
    run_unified_qec_benchmark,
)

__version__ = "1.0.0"
__all__ = [
    "BBGTUnifiedQEC",
    "DeterministicInstantonPredictor",
    "TTB3BridgeCodec",
    "generate_binary_icosahedral_group",
    "run_unified_qec_benchmark",
]
