"""Representative time-dependent hybrid FEM--NN branch for Chapter 4."""

from .temporal import (
    ClosureNet,
    P1LineMesh,
    TemporalConfig,
    TemporalHybrid,
)

__all__ = ["ClosureNet", "P1LineMesh", "TemporalConfig", "TemporalHybrid"]

