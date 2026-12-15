"""Упругие столкновения шаров в вертикальном сосуде. Ось z направлена вверх."""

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


def initialize(seed: int = cfg.SEED) -> Gas:
    layer: Array = np.array([cfg.WIDTH, cfg.WIDTH, cfg.LAYER])
    if not 0 < cfg.LAYER <= cfg.HEIGHT:
        raise ValueError(
            f"Высота слоя должна быть в пределах 0 < LAYER <= {cfg.HEIGHT} м, "
            f"получено LAYER={cfg.LAYER} м"
        )
    if min(cfg.GRID) <= 0:
        raise ValueError(f"Все размеры сетки должны быть ≥ 1. GRID={cfg.GRID}")
    spacing = layer / cfg.GRID
    for axis, distance in zip("xyz", spacing):
        if distance <= cfg.D:
            raise ValueError(
                f"Шаг сетки по оси {axis} равен {distance} м. "
                f"Он должен быть больше диаметра шарика D={cfg.D} м. "
                f"Уменьшите число частиц по оси {axis} в GRID."
            )

    indices = np.indices(cfg.GRID).reshape(3, -1).T
    r = (indices + 0.5) * spacing

    rng = np.random.default_rng(seed)
    v = rng.normal(size=r.shape)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= np.sqrt(3 * cfg.K * cfg.TEMP / cfg.MASS)
    return Gas(r, v)


def walls(gas: Gas) -> float:
    """Отражение с учётом перелёта. Измеряем импульс на стенке x = 0."""
    r, v = gas.r, gas.v
    impulse = 2 * cfg.MASS * (-v[r[:, 0] < 0, 0]).clip(min=0).sum()

    low = r < 0
    r[low] *= -1
    v[low] = np.abs(v[low])

    limit = np.array([cfg.WIDTH, cfg.WIDTH, cfg.HEIGHT])
    high = r > limit
    r[high] = (2 * limit - r)[high]
    v[high] = -np.abs(v[high])
    return float(impulse)


def collide(gas: Gas) -> None:
    """Раздвигаем шары и обмениваем нормальные компоненты скорости."""
    r, v = gas.r, gas.v
    pairs = cKDTree(r).query_pairs(cfg.D, output_type="ndarray")
    for i, j in pairs:
        delta = r[i] - r[j]
        distance = np.linalg.norm(delta)
        if distance > cfg.D:
            continue
        if distance == 0:
            raise ValueError(f"Центры {i} и {j} совпали. Уменьшите DT.")

        normal = delta / distance
        shift = normal * (cfg.D - distance) / 2
        r[i] += shift
        r[j] -= shift

        relative = (v[i] - v[j]) @ normal
        if relative < 0:
            v[i] -= relative * normal
            v[j] += relative * normal


def step(gas: Gas, dt: float = cfg.DT) -> float:
    """Шаг Верле. Возвращает импульс на левой стенке, кг·м/с."""
    if dt <= 0:
        raise ValueError(f"Шаг времени должен быть положительным. dt={dt} с")
    if cfg.G < 0:
        raise ValueError(
            f"Модуль ускорения не может быть отрицательным. G={cfg.G} м/с²"
        )
    speed = np.linalg.norm(gas.v, axis=1).max()
    travel = 2 * (speed + cfg.G * dt) * dt
    if travel > cfg.MAX_TRAVEL:
        raise ValueError(
            f"За шаг dt={dt} с шарики могут сблизиться на {travel} м. "
            f"Предел MAX_TRAVEL={cfg.MAX_TRAVEL} м. Уменьшите dt."
        )

    gas.v[:, 2] -= cfg.G * dt / 2
    gas.r += gas.v * dt
    impulse = walls(gas)
    collide(gas)
    impulse += walls(gas)
    gas.v[:, 2] -= cfg.G * dt / 2
    return impulse


def energy(gas: Gas) -> float:
    kinetic = cfg.MASS * np.sum(gas.v**2) / 2
    potential = cfg.MASS * cfg.G * gas.r[:, 2].sum()
    return float(kinetic + potential)
