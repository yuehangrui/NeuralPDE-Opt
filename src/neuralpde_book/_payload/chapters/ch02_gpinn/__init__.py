"""Fixed-grid, one-dimensional gradient-enhanced PINN teaching workflow."""

__all__ = [
    "GPINNObjective", "ObjectiveTerms", "RunConfig", "evaluate_run",
    "load_run", "train", "verify",
]


def __getattr__(name):
    """Keep accuracy/status imports free of the numerical runtime."""
    if name not in __all__:
        raise AttributeError(name)
    from importlib import import_module
    module = ".objective" if name in ("GPINNObjective", "ObjectiveTerms") else ".training"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
