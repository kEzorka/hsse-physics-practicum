"""Движение твёрдых шаров в прямоугольном сосуде."""

from dataclasses import dataclass

import config as cfg
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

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

    if np.prod(cfg.GRID) < 2:
        raise ValueError("Нужно хотя бы две частицы")

    indices = np.indices(cfg.GRID).reshape(3, -1).T
    r: Array = (indices + 0.5) * (box / cfg.GRID)

    rng = np.random.default_rng(seed)
    v: Array = rng.normal(size=r.shape)
    v[:, 0] *= cfg.ANISOTROPY

    v -= v.mean(axis=0)
    v *= np.sqrt(cfg.K * cfg.TEMP / (cfg.MASS * np.mean(v**2)))

    return Gas(r, v)


def walls(gas: Gas, fixed: bool = True) -> float:
    """Отражение с учётом перелёта. Возвращает модуль импульса на левую стенку."""
    r, v = gas.r, gas.v

    impulse = 2 * cfg.MASS * (-v[r[:, 0] < 0, 0]).clip(min=0).sum()

    low = r < 0
    r[low] *= -1
    v[low] = np.abs(v[low])

    limit: Array = np.array([gas.length if fixed else np.inf, cfg.WIDTH, cfg.WIDTH])

    high = r > limit
    r[high] = (2 * limit - r)[high]
    v[high] = -np.abs(v[high])

    return float(impulse)


def collide(gas: Gas) -> None:
    r, v = gas.r, gas.v

    pairs = cKDTree(r).query_pairs(cfg.D, output_type="ndarray")

    for i, j in pairs:
        delta: Array = r[i] - r[j]
        distance = np.linalg.norm(delta)

        if distance > cfg.D:
            continue

        if distance == 0:
            raise ValueError("Центры совпали, уменьшите шаг")

        normal: Array = delta / distance
        shift: Array = normal * (cfg.D - distance) / 2

        r[i] += shift
        r[j] -= shift

        relative = (v[i] - v[j]) @ normal

        if relative < 0:
            v[i] -= relative * normal
            v[j] += relative * normal


def piston(gas: Gas) -> None:
    """Упругие удары о правую стенку конечной массы вдоль x."""
    for i in np.flatnonzero(gas.r[:, 0] > gas.length):
        gas.r[i, 0] = 2 * gas.length - gas.r[i, 0]

        relative = gas.v[i, 0] - gas.speed

        if relative > 0:
            impulse = 2 * relative / (1 / cfg.MASS + 1 / cfg.PISTON_MASS)

            gas.v[i, 0] -= impulse / cfg.MASS
            gas.speed += impulse / cfg.PISTON_MASS


def step(gas: Gas, dt: float, pressure: float | None = None) -> float:
    fixed: bool = pressure is None

    if pressure is not None:
        if pressure < 0:
            raise ValueError("Отрицательное внешнее давление")

        acceleration: float = -pressure * cfg.WIDTH**2 / cfg.PISTON_MASS
        gas.speed += acceleration * dt / 2

    vmax = np.sqrt(np.max(np.sum(gas.v**2, axis=1)))

    if dt <= 0 or max(2 * vmax, vmax + abs(gas.speed)) * dt > cfg.MAX_TRAVEL:
        raise ValueError("Проверьте шаг времени, возможен пропуск столкновения")

    gas.r += gas.v * dt

    if pressure is not None:
        gas.length += gas.speed * dt

        if gas.length <= cfg.D:
            raise ValueError("Сосуд слишком мал")

        gas.speed += acceleration * dt / 2

        piston(gas)

    impulse = walls(gas, fixed)

    collide(gas)

    if pressure is not None:
        piston(gas)

    return impulse + walls(gas, fixed)
