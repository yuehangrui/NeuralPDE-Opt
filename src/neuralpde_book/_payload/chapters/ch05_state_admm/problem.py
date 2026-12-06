"""Public state-constrained problem and bounded, explicit numerical budgets."""

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Problem:
    alpha: float = 0.001
    cap: float = 0.2
    source: float = 0.0

    def __post_init__(self):
        for name in ("alpha", "cap", "source"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("problem parameters must be finite real numbers")
        if self.alpha <= 0 or self.cap <= 0:
            raise ValueError("alpha and compatible constant state cap must be positive")

    def fields(self, points):
        points = np.asarray(points)
        return (
            np.full(points.shape[:-1], self.source, dtype=np.float64),
            np.sin(np.pi * points[..., 0]) * np.sin(np.pi * points[..., 1]),
        )


@dataclass(frozen=True)
class Config:
    inner: str = "neural"
    grid: int = 8
    alpha: float = 0.001
    cap: float = 0.2
    source: float = 0.0
    beta: float = 1.0
    outer_steps: int = 20
    inner_steps: int = 40
    tolerance: float = 1e-6
    inner_tolerance: float = 1e-7
    width: int = 16
    depth: int = 2
    seed: int = 0
    learning_rate: float = 1.0
    device: str = "cpu"

    def problem(self):
        return Problem(self.alpha, self.cap, self.source)

    def validate(self):
        self.problem()
        if self.inner not in ("exact", "neural"):
            raise ValueError("inner must be exact or neural")
        for name in ("grid", "outer_steps", "inner_steps", "width", "depth", "seed"):
            value = getattr(self, name)
            minimum = {"grid": 4, "width": 2, "seed": 0}.get(name, 1)
            if type(value) is not int or value < minimum:
                raise ValueError("invalid integer budget: " + name)
        for name in ("beta", "tolerance", "inner_tolerance", "learning_rate"):
            value = getattr(self, name)
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(name + " must be finite and positive")
        if not isinstance(self.device, str) or not (
            self.device == "cpu" or self.device == "cuda"
            or (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device must be cpu, cuda, or cuda:index")
        return self
