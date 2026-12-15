"""Полёт камня с уровня земли. Ось y направлена вверх."""

from dataclasses import dataclass

import config as cfg
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

Array = NDArray[np.float64]


@dataclass
class Flight:
    t: Array
    x: Array
    y: Array
    vx: Array
    vy: Array


class Landing:
    """Останавливаем расчёт при пересечении земли на спуске."""

    direction = -1
    terminal = True

    def __call__(self, t: float, state: Array) -> float:
        return float(state[1])


def simulate(
    speed: float = cfg.SPEED,
    angle: float = cfg.ANGLE,
    mass: float = cfg.MASS,
    linear: float = 0.0,
    quadratic: float = 0.0,
) -> Flight:
    """Угол в градусах от горизонта. По умолчанию воздух не учитывается."""

    if not np.isfinite([speed, angle, mass, linear, quadratic]).all():
        raise ValueError("Параметры броска должны быть конечными")

    if speed <= 0 or mass <= 0:
        raise ValueError("Скорость и масса должны быть положительными")

    if not 0 < angle <= 90:
        raise ValueError("Угол должен быть в пределах (0, 90] градусов")

    if linear < 0 or quadratic < 0:
        raise ValueError("Коэффициенты сопротивления не могут быть отрицательными")

    def derivatives(t: float, state: Array) -> tuple[float, float, float, float]:
        _, _, vx, vy = state

        drag = (linear + quadratic * np.hypot(vx, vy)) / mass

        return vx, vy, -drag * vx, -cfg.G - drag * vy

    alpha = np.radians(angle)

    vx = speed * np.cos(alpha) if angle < 90 else 0.0
    vy = speed * np.sin(alpha)

    initial_drag = (linear + quadratic * speed) / mass
    rise_time = vy / (cfg.G + initial_drag * vy)

    result = solve_ivp(
        derivatives,
        (0, cfg.MAX_TIME),
        (0, 0, vx, vy),
        events=Landing(),
        first_step=min(rise_time, cfg.MAX_TIME),
        dense_output=True,
        rtol=cfg.RTOL,
        atol=cfg.ATOL,
    )

    if not result.success:
        raise RuntimeError(result.message)

    if result.status == 0:
        raise RuntimeError("Камень не достиг земли. Увеличьте MAX_TIME в config.py")

    t = np.linspace(0, result.t[-1], cfg.POINTS)

    x, y, vx, vy = result.sol(t)

    return Flight(t, x, y, vx, vy)
