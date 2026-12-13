"""Сравнение с идеальным одноатомным газом."""

import config as cfg
import numpy as np
from model import Array


def poisson(volume: Array, v0: float, t0: float) -> Array:
    return t0 * (v0 / volume) ** (cfg.GAMMA - 1)


def final_state(n: int, v0: float, t0: float, load: float) -> tuple[float, float]:
    """После скачка нагрузка постоянна. Поршень в конце считаем покоящимся."""
    volume: float = (n * cfg.K * t0 / load + (cfg.GAMMA - 1) * v0) / cfg.GAMMA

    return volume, load * volume / (n * cfg.K)


def sound_speed(t0: float) -> float:
    return float(np.sqrt(cfg.GAMMA * cfg.K * t0 / cfg.MASS))
