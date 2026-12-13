import numpy as np
import pytest

import config as cfg
import model


def test_initialize_has_zero_mean_momentum_and_requested_temperature(monkeypatch):
    monkeypatch.setattr(cfg, "GRID", (3, 2, 2))

    gas = model.initialize(seed=123)

    assert gas.r.shape == (12, 3)
    assert gas.v.shape == (12, 3)
    assert gas.r[:, 0].min() >= 0
    assert np.mean(gas.v, axis=0) == pytest.approx(np.zeros(3), abs=1e-12)

    temperature = (
        cfg.MASS * np.mean(np.sum(gas.v**2, axis=1)) / (3 * cfg.K)
    )
    assert temperature == pytest.approx(cfg.TEMP, rel=1e-12)


@pytest.mark.parametrize(
    ("grid", "message"),
    (
        ((1, 1, 1), "Нужно хотя бы две частицы"),
        ((40, 5, 5), "недостаточно места"),
    ),
)
def test_initialize_rejects_invalid_grid(monkeypatch, grid, message):
    monkeypatch.setattr(cfg, "GRID", grid)
    if grid == (40, 5, 5):
        monkeypatch.setattr(cfg, "LENGTH", cfg.D / 100)

    with pytest.raises(ValueError, match=message):
        model.initialize()


def test_walls_reflect_particles_and_count_left_impulse():
    gas = model.Gas(
        r=np.array([[-cfg.D, cfg.WIDTH / 2, cfg.WIDTH / 2],
                    [cfg.LENGTH + cfg.D, cfg.WIDTH / 2, cfg.WIDTH / 2]]),
        v=np.array([[-2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
    )

    impulse = model.walls(gas)

    assert gas.r[0, 0] == pytest.approx(cfg.D)
    assert gas.r[1, 0] == pytest.approx(cfg.LENGTH - cfg.D)
    assert gas.v[0, 0] == pytest.approx(2.0)
    assert gas.v[1, 0] == pytest.approx(-3.0)
    assert impulse == pytest.approx(4 * cfg.MASS)


def test_collide_exchanges_normal_velocity_for_head_on_particles():
    gas = model.Gas(
        r=np.array([[0.0, 0.0, 0.0], [cfg.D / 2, 0.0, 0.0]]),
        v=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    )

    model.collide(gas)

    assert gas.v[0, 0] == pytest.approx(-1.0)
    assert gas.v[1, 0] == pytest.approx(1.0)
    assert np.linalg.norm(gas.r[1] - gas.r[0]) >= cfg.D


def test_collide_rejects_coincident_centers():
    gas = model.Gas(
        r=np.zeros((2, 3)),
        v=np.zeros((2, 3)),
    )

    with pytest.raises(ValueError, match="Центры совпали"):
        model.collide(gas)


def test_oblique_collision_conserves_momentum_and_energy():
    gas = model.Gas(
        r=cfg.D * np.array([[0.5, 1.0, 1.0], [1.49, 1.0, 1.0]]),
        v=np.array([[2.0, 3.0, 0.0], [-1.0, 4.0, 0.0]]),
    )
    initial_momentum = gas.v.sum(axis=0)
    initial_energy = np.sum(gas.v**2)

    model.collide(gas)

    np.testing.assert_allclose(gas.v, [[-1.0, 3.0, 0.0], [2.0, 4.0, 0.0]])
    np.testing.assert_allclose(gas.v.sum(axis=0), initial_momentum)
    assert np.sum(gas.v**2) == pytest.approx(initial_energy)
    assert np.linalg.norm(gas.r[1] - gas.r[0]) == pytest.approx(cfg.D)

    model.collide(gas)
    assert gas.v[0, 0] == pytest.approx(-1.0)


def test_step_resolves_particle_pair_next_to_wall():
    gas = model.Gas(
        r=cfg.D * np.array([[0.02, 1.0, 1.0], [1.03, 1.0, 1.0]]),
        v=cfg.D / cfg.DT * np.array([[-0.02, 0.0, 0.0], [-0.08, 0.0, 0.0]]),
    )

    assert model.step(gas, cfg.DT) > 0
    assert np.all(gas.r >= 0)
    assert gas.v[0, 0] > 0


def test_piston_collision_conserves_momentum_and_energy():
    gas = model.Gas(
        r=np.array([[cfg.LENGTH + cfg.D / 10, 0.0, 0.0]]),
        v=np.array([[4.0, 2.0, 0.0]]),
        speed=-1.0,
    )
    mass_ratio = cfg.PISTON_MASS / cfg.MASS

    model.piston(gas)

    particle_speed = gas.v[0, 0]
    assert particle_speed + mass_ratio * gas.speed == pytest.approx(4.0 - mass_ratio)
    assert particle_speed**2 + mass_ratio * gas.speed**2 == pytest.approx(16.0 + mass_ratio)
    assert gas.speed - particle_speed == pytest.approx(5.0)
    assert gas.v[0, 1] == pytest.approx(2.0)


@pytest.mark.parametrize("dt", (0.0, -1e-12))
def test_step_rejects_non_positive_dt(dt):
    gas = model.Gas(
        r=np.array([[cfg.LENGTH / 2, cfg.WIDTH / 2, cfg.WIDTH / 2]]),
        v=np.zeros((1, 3)),
    )

    with pytest.raises(ValueError, match="Проверьте шаг времени"):
        model.step(gas, dt)


def test_step_rejects_negative_external_pressure():
    gas = model.initialize(seed=1)

    with pytest.raises(ValueError, match="Отрицательное внешнее давление"):
        model.step(gas, cfg.DT, pressure=-1.0)


def test_step_rejects_too_large_particle_travel():
    gas = model.Gas(
        r=np.zeros((1, 3)),
        v=np.array([[cfg.D / cfg.DT, 0.0, 0.0]]),
    )

    with pytest.raises(ValueError, match="шаг"):
        model.step(gas, cfg.DT)
