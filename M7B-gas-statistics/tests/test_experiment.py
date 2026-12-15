import config as cfg
import numpy as np
import pytest
from experiment import height_density, run, speed_density
from model import initialize
from scipy.integrate import trapezoid


def test_snapshot_after_dt_change(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "DT", cfg.DT / 2)
    monkeypatch.setattr(cfg, "BLOCK", 1)
    monkeypatch.setattr(cfg, "BLOCKS", 1)
    monkeypatch.setattr(cfg, "TAIL", 1)
    gas = initialize()
    result = run()
    # За первый шаг шарики ещё не успевают столкнуться
    z = gas.r[:, 2] + gas.v[:, 2] * cfg.DT - cfg.G * cfg.DT**2 / 2
    np.testing.assert_allclose(result.heights[0], z, rtol=1e-12, atol=0)
    assert result.time[-1] == pytest.approx(cfg.DT, abs=0)


def test_no_gravity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "G", 0.0)
    z = np.linspace(0, cfg.HEIGHT)
    np.testing.assert_allclose(height_density(z, cfg.TEMP), 1 / cfg.HEIGHT)


def test_height_distribution() -> None:
    z = np.linspace(0, cfg.HEIGHT, 10001)
    p = height_density(z, cfg.TEMP)
    ratio = np.exp(-cfg.MASS * cfg.G * cfg.HEIGHT / (cfg.K * cfg.TEMP))
    assert p[-1] / p[0] == pytest.approx(ratio)
    assert trapezoid(p, z) == pytest.approx(1, rel=1e-8)


def test_maxwell_distribution() -> None:
    # За 10 стандартными отклонениями вклад хвоста пренебрежимо мал
    v = np.linspace(0, 10 * np.sqrt(cfg.K * cfg.TEMP / cfg.MASS), 10001)
    p = speed_density(v, cfg.TEMP)
    assert trapezoid(p, v) == pytest.approx(1, rel=1e-10)
    kinetic = cfg.MASS * trapezoid(v**2 * p, v) / 2
    assert kinetic == pytest.approx(1.5 * cfg.K * cfg.TEMP, rel=1e-10, abs=0)


@pytest.mark.parametrize(
    ("name", "value"),
    [("BLOCK", 0), ("BLOCKS", 0), ("TAIL", 0), ("TAIL", cfg.BLOCKS + 1)],
)
def test_invalid_blocks(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: int,
) -> None:
    monkeypatch.setattr(cfg, name, value)
    with pytest.raises(ValueError, match=f"{name}={value}"):
        run()
