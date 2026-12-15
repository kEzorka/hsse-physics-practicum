import config as cfg
import numpy as np
import pytest
from model import Gas, collide, energy, initialize, step, walls


def test_initial_layer_and_equal_energies() -> None:
    gas = initialize()
    assert len(gas.r) >= 1000
    assert np.all((gas.r[:, 2] >= 0) & (gas.r[:, 2] <= cfg.LAYER))
    kinetic = cfg.MASS * np.sum(gas.v**2, axis=1) / 2
    np.testing.assert_allclose(kinetic, 1.5 * cfg.K * cfg.TEMP, rtol=1e-14)


def test_free_fall() -> None:
    gas = Gas(np.full((1, 3), cfg.WIDTH / 2), np.zeros((1, 3)))
    z = gas.r[0, 2]
    for _ in range(cfg.BLOCK):
        step(gas)
    t = cfg.BLOCK * cfg.DT
    assert gas.r[0, 2] == pytest.approx(z - cfg.G * t**2 / 2, rel=1e-12, abs=0)
    assert gas.v[0, 2] == pytest.approx(-cfg.G * t, rel=1e-12)


def test_oblique_collision() -> None:
    r = np.array([[0.0, 0, 0], [0.9 * cfg.D, 0, 0]])
    gas = Gas(r, np.array([[2.0, 3, 0], [-1.0, 0, 1]]))
    before = energy(gas)
    momentum = gas.v.sum(axis=0)
    collide(gas)
    np.testing.assert_allclose(gas.v, [[-1, 3, 0], [2, 0, 1]])
    np.testing.assert_allclose(gas.v.sum(axis=0), momentum)
    assert energy(gas) == pytest.approx(before, rel=1e-14, abs=0)
    assert gas.r[1, 0] - gas.r[0, 0] == pytest.approx(cfg.D, abs=0)


def test_wall_impulse_and_reflection() -> None:
    r = np.array([[-cfg.D, cfg.D, cfg.HEIGHT + cfg.D]])
    gas = Gas(r, np.array([[-3.0, 1, 2]]))
    assert walls(gas) == pytest.approx(6 * cfg.MASS, abs=0)
    expected = [[cfg.D, cfg.D, cfg.HEIGHT - cfg.D]]
    np.testing.assert_allclose(gas.r, expected, atol=0)
    np.testing.assert_allclose(gas.v, [[3, 1, -2]])


def test_energy_drift() -> None:
    gas = initialize()
    initial = energy(gas)
    # Допускаем до 0.1% на отражениях в поле тяжести
    for _ in range(10):
        for _ in range(cfg.BLOCK):
            step(gas)
        assert abs(energy(gas) / initial - 1) < 1e-3


def test_large_step_rejected() -> None:
    with pytest.raises(ValueError, match="шаг"):
        step(initialize(), 10 * cfg.DT)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("LAYER", 2 * cfg.HEIGHT, "LAYER="),
        ("GRID", (10, 0, 10), "GRID="),
        ("GRID", (10, 10, 100), "оси z"),
    ],
)
def test_invalid_layer(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: float | tuple[int, int, int],
    message: str,
) -> None:
    monkeypatch.setattr(cfg, name, value)
    with pytest.raises(ValueError, match=message):
        initialize()
