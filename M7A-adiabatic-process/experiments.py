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


def wave(gas: Gas, p0: float) -> tuple[Array, Array, Array, float]:
    """Два неподвижных слоя измеряют скорость потока к левой стенке."""
    centers: Array = np.array(cfg.SENSORS) * cfg.LENGTH
    width: float = cfg.SENSOR_WIDTH * cfg.LENGTH

    if not 0 < width / 2 < centers[1] < centers[0] < cfg.LENGTH - width / 2:
        raise ValueError("Укажите два слоя внутри сосуда от правого к левому")

    if not 0 < cfg.SMOOTH <= cfg.WAVE_BLOCKS or cfg.SMOOTH % 2 == 0:
        raise ValueError("Для сглаживания нужно нечётное число отсчётов")

    signals: Array = np.zeros((2, cfg.WAVE_BLOCKS))
    source: Gas = Gas(gas.r.copy(), gas.v.copy())

    for _ in range(cfg.REPEATS):
        run(source, cfg.SPACING)
        sample: Gas = Gas(source.r.copy(), source.v.copy())

        for i in range(cfg.WAVE_BLOCKS):
            for _ in range(cfg.BLOCK):
                step(sample, cfg.DT, p0 * cfg.RATIO)

            for j, x in enumerate(centers):
                inside = np.abs(sample.r[:, 0] - x) < width / 2

                if x + width / 2 > sample.length or not inside.any():
                    raise ValueError("Датчик вышел из газа или слой пуст")

                signals[j, i] -= sample.v[inside, 0].mean() / cfg.REPEATS

    times: Array = np.arange(1, cfg.WAVE_BLOCKS + 1) * cfg.BLOCK * cfg.DT
    threshold = cfg.THRESHOLD * np.sqrt(cfg.K * cfg.TEMP / cfg.MASS)

    arrivals: Array = np.zeros(2)

    for j in range(2):
        padded = np.pad(signals[j], cfg.SMOOTH // 2, mode="edge")
        signals[j] = np.convolve(padded, np.ones(cfg.SMOOTH) / cfg.SMOOTH, "valid")

        hits = np.flatnonzero(signals[j] >= threshold)

        if not hits.size or hits[0] == 0:
            raise ValueError("Не удалось выделить фронт волны")

        i = hits[0]
        arrivals[j] = np.interp(
            threshold, signals[j, i - 1 : i + 1], times[i - 1 : i + 1]
        )

    if arrivals[1] <= arrivals[0]:
        raise ValueError("Не удалось определить задержку между датчиками")

    speed = (centers[0] - centers[1]) / (arrivals[1] - arrivals[0])

    return times, signals, arrivals, float(speed)
