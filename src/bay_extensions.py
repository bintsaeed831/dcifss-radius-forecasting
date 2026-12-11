# bay_extensions.py
import numpy as np

def n_folds_ext(T, cfg, t0):
    """Calculates the number of rolling folds for the extended dataset structure."""
    N = T - t0
    n = 0
    while cfg["init"] + n * cfg["step"] + cfg["val"] + cfg["test"] <= N:
        n += 1
    return n if cfg.get("max_folds") is None else min(n, cfg["max_folds"])
