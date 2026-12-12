"""Движение твёрдых шаров в прямоугольном сосуде."""

from dataclasses import dataclass

import config as cfg
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class Gas:
    r: Array
    v: Array
    length: float = cfg.LENGTH
    speed: float = 0.0  # скорость правой стенки


def initialize(seed: int = cfg.SEED) -> Gas:
    box: Array = np.array([cfg.LENGTH, cfg.WIDTH, cfg.WIDTH])

    if min(cfg.GRID) <= 0 or cfg.D <= 0 or min(box / cfg.GRID) <= cfg.D:
        raise ValueError("Для шаров недостаточно места на сетке")

    if min(cfg.MASS, cfg.TEMP, cfg.PISTON_MASS) <= 0:
        raise ValueError("Массы и температура должны быть положительными")

    indices = np.indices(cfg.GRID).reshape(3, -1).T
    r: Array = (indices + 0.5) * (box / cfg.GRID)

    rng = np.random.default_rng(seed)
    v: Array = rng.normal(size=r.shape)
    v[:, 0] *= cfg.ANISOTROPY

    v -= v.mean(axis=0)
    v *= np.sqrt(cfg.K * cfg.TEMP / (cfg.MASS * np.mean(v**2)))

    return Gas(r, v)
