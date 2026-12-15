import config as cfg
import numpy as np
import pytest
from model import simulate

# Допускаем накопление ошибки интегрирования и интерполяции между шагами
RTOL = 10 * cfg.RTOL


@pytest.mark.parametrize("angle", (*cfg.ANGLES, 0.001))
def test_vacuum(angle: float) -> None:
    flight = simulate(angle=angle)

    alpha = np.radians(angle)

    vx = cfg.SPEED * np.cos(alpha)
    vy = cfg.SPEED * np.sin(alpha)

    duration = 2 * vy / cfg.G

    assert flight.t[-1] == pytest.approx(duration, rel=RTOL)
    assert flight.x[-1] == pytest.approx(vx * duration, rel=RTOL)

    expected = vy * flight.t - cfg.G * flight.t**2 / 2

    np.testing.assert_allclose(flight.y, expected, rtol=RTOL, atol=cfg.ATOL)


def test_linear_drag() -> None:
    k = cfg.LINEAR[-1]

    flight = simulate(linear=k)

    tau = cfg.MASS / k

    alpha = np.radians(cfg.ANGLE)

    vx = cfg.SPEED * np.cos(alpha)
    vy = cfg.SPEED * np.sin(alpha)

    factor = tau * (1 - np.exp(-flight.t / tau))
    expected_y = (vy + cfg.G * tau) * factor - cfg.G * tau * flight.t

    np.testing.assert_allclose(flight.x, vx * factor, rtol=RTOL)
    np.testing.assert_allclose(flight.y, expected_y, atol=RTOL * max(flight.y))


def test_vertical_quadratic_drag() -> None:
    k = cfg.QUADRATIC[-1]

    flight = simulate(angle=90, quadratic=k)

    # Скорость при возвращении на исходную высоту
    impact = cfg.SPEED / np.sqrt(1 + k * cfg.SPEED**2 / (cfg.MASS * cfg.G))

    assert flight.vy[-1] == pytest.approx(-impact, rel=RTOL)
    assert np.all(flight.x == 0)


@pytest.mark.parametrize("k", cfg.QUADRATIC[1:])
def test_quadratic_drag_uses_total_speed(k: float) -> None:
    flight = simulate(quadratic=k)

    speed = np.hypot(flight.vx, flight.vy)
    energy = cfg.MASS * (speed**2 / 2 + cfg.G * flight.y)

    assert np.all(np.diff(energy) < 0)

    # Потеря энергии равна работе против сопротивления
    work = np.trapezoid(k * speed**3, flight.t)

    assert energy[0] - energy[-1] == pytest.approx(work, rel=5 / cfg.POINTS**2)

    assert flight.t[-1] > 0
    assert np.all(flight.y[1:-1] > 0)
    assert flight.y[-1] == pytest.approx(0, abs=cfg.ATOL)


@pytest.mark.parametrize(
    "params",
    [
        {"angle": 0},
        {"angle": 91},
        {"speed": 0},
        {"mass": 0},
        {"linear": -1},
        {"quadratic": -1},
        {"speed": np.nan},
    ],
)
def test_invalid_parameters(params: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        simulate(**params)


def test_unfinished_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "MAX_TIME", 0.01)

    with pytest.raises(RuntimeError, match="MAX_TIME"):
        simulate()
