"""Измерения в численных опытах М7А."""

import config as cfg
import numpy as np
from model import Array, Gas, initialize, step


def measure(gas: Gas, impulse: float, duration: float) -> dict[str, float]:
    layer = (gas.r[:, 0] / gas.length * cfg.LAYERS).astype(int)
    layer = layer.clip(0, cfg.LAYERS - 1)

    count = np.bincount(layer)
    thermal: Array = gas.v.copy()

    for axis in range(3):
        total = np.bincount(layer, weights=gas.v[:, axis])
        thermal[:, axis] -= total[layer] / count[layer]

    dof = len(gas.v) - np.count_nonzero(count)

    if dof <= 0:
        raise ValueError("Слишком мало частиц на слой")

    temperatures: Array = cfg.MASS * (thermal**2).sum(axis=0) / (cfg.K * dof)

    return {
        "volume": gas.length * cfg.WIDTH**2,
        "pressure": impulse / (duration * cfg.WIDTH**2),
        "energy": cfg.MASS * np.sum(gas.v**2) / 2,
        "temperature": temperatures.mean(),
        "tx": temperatures[0],
        "ty": temperatures[1],
        "tz": temperatures[2],
    }


def run(
    gas: Gas, blocks: int, dt: float = cfg.DT, loads: Array | None = None
) -> dict[str, Array]:
    """Меняет состояние газа и возвращает временные ряды измерений."""
    if blocks <= 0 or (loads is not None and len(loads) != blocks):
        raise ValueError("Проверьте число интервалов и длину ряда давлений")

    rows: list[dict[str, float]] = []
    work: float = 0.0

    for i in range(blocks):
        load: float | None = None if loads is None else float(loads[i])

        start: float = gas.length
        impulse: float = 0.0

        for _ in range(cfg.BLOCK):
            impulse += step(gas, dt, load)

        row: dict[str, float] = measure(gas, impulse, cfg.BLOCK * dt)
        row["time"] = (i + 1) * cfg.BLOCK * dt

        if load is not None:
            work += load * cfg.WIDTH**2 * (start - gas.length)

            row["work"] = work
            row["total"] = row["energy"] + cfg.PISTON_MASS * gas.speed**2 / 2
            row["external"] = load

        rows.append(row)

    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def equilibrium(seed: int = cfg.SEED) -> tuple[Gas, dict[str, Array]]:
    gas: Gas = initialize(seed)

    return gas, run(gas, cfg.RELAX)


def average(series: Array) -> float:
    return float(series[-cfg.TAIL :].mean())


def slow(gas: Gas, p0: float) -> dict[str, Array]:
    loads: Array = np.linspace(p0, p0 * cfg.RATIO, cfg.SLOW)

    return run(gas, cfg.SLOW, loads=loads)


def sudden(gas: Gas, p0: float) -> dict[str, Array]:
    loads: Array = np.full(cfg.FAST, p0 * cfg.RATIO)

    return run(gas, cfg.FAST, loads=loads)
