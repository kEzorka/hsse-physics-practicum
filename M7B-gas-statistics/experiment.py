"""Измерения при установлении равновесия и теоретические плотности."""

from dataclasses import dataclass

import config as cfg
import numpy as np
from model import Array, energy, initialize, step


@dataclass
class Result:
    time: Array
    temperature: Array
    mean_height: Array
    total_energy: Array
    pressure: Array
    speeds: Array
    heights: Array


def run() -> Result:
    if cfg.BLOCK <= 0:
        raise ValueError(f"В блоке нужен хотя бы один шаг. BLOCK={cfg.BLOCK}")
    if cfg.BLOCKS <= 0:
        raise ValueError(f"Нужен хотя бы один блок. BLOCKS={cfg.BLOCKS}")
    if not 1 <= cfg.TAIL <= cfg.BLOCKS:
        raise ValueError(
            f"Для усреднения нужно от 1 до {cfg.BLOCKS} блоков, "
            f"получено TAIL={cfg.TAIL}"
        )

    gas = initialize(cfg.SEED)
    duration = cfg.BLOCK * cfg.DT
    time = np.arange(cfg.BLOCKS + 1, dtype=np.float64) * duration
    temperature = np.empty_like(time)
    mean_height = np.empty_like(time)
    total_energy = np.empty_like(time)
    pressure = np.empty(cfg.BLOCKS)
    speeds = np.empty((cfg.TAIL, len(gas.r)))
    heights = np.empty_like(speeds)

    start = cfg.BLOCKS + 1 - cfg.TAIL
    for i in range(cfg.BLOCKS + 1):
        if i > 0:
            impulse = 0.0
            for _ in range(cfg.BLOCK):
                impulse += step(gas, cfg.DT)
            pressure[i - 1] = impulse / (cfg.WIDTH * cfg.HEIGHT * duration)

        temperature[i] = cfg.MASS * np.mean(gas.v**2) / cfg.K
        mean_height[i] = gas.r[:, 2].mean()
        total_energy[i] = energy(gas)
        if i >= start:
            speeds[i - start] = np.linalg.norm(gas.v, axis=1)
            heights[i - start] = gas.r[:, 2]

    return Result(
        time, temperature, mean_height, total_energy, pressure, speeds, heights
    )


def speed_density(v: Array, temperature: float) -> Array:
    """Распределение Максвелла по модулю скорости, с/м."""
    if temperature <= 0:
        raise ValueError(f"Требуется T > 0 К. Получено T={temperature} К")
    a = cfg.MASS / (2 * cfg.K * temperature)
    density = 4 * np.pi * (a / np.pi) ** 1.5 * v**2 * np.exp(-a * v**2)
    return np.where(v >= 0, density, 0.0)


def height_density(z: Array, temperature: float) -> Array:
    """Распределение Больцмана в сосуде конечной высоты, 1/м."""
    if temperature <= 0:
        raise ValueError(f"Требуется T > 0 К. Получено T={temperature} К")
    a = cfg.MASS * cfg.G / (cfg.K * temperature)
    if a == 0:
        density = np.full_like(z, 1 / cfg.HEIGHT, dtype=float)
    else:
        density = a * np.exp(-a * z) / (-np.expm1(-a * cfg.HEIGHT))
    return np.where((z >= 0) & (z <= cfg.HEIGHT), density, 0.0)
