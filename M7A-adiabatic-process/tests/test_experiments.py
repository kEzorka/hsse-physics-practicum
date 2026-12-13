import numpy as np
import pytest

import config as cfg
import experiments
import model


def test_measure_returns_physically_meaningful_series():
    r = np.array([
        [cfg.LENGTH / 4, cfg.WIDTH / 2, cfg.WIDTH / 2],
        [cfg.LENGTH / 4, cfg.WIDTH / 3, cfg.WIDTH / 2],
        [3 * cfg.LENGTH / 4, cfg.WIDTH / 2, cfg.WIDTH / 2],
        [3 * cfg.LENGTH / 4, cfg.WIDTH / 3, cfg.WIDTH / 2],
    ])
    v = np.array([
        [1.0, 0.0, 0.0],
        [1.0, 2.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 2.0, 0.0],
    ])
    gas = model.Gas(r=r, v=v)

    result = experiments.measure(gas, impulse=4.0, duration=2.0)

    assert result["volume"] == pytest.approx(cfg.LENGTH * cfg.WIDTH**2)
    assert result["pressure"] == pytest.approx(4.0 / (2.0 * cfg.WIDTH**2))
    assert result["energy"] == pytest.approx(cfg.MASS * 6.0)
    assert all(np.isfinite(value) for value in result.values())


def test_run_validates_block_count_and_load_length():
    gas = model.Gas(
        r=np.array([[cfg.LENGTH / 2, cfg.WIDTH / 2, cfg.WIDTH / 2]]),
        v=np.zeros((1, 3)),
    )

    with pytest.raises(ValueError, match="число интервалов"):
        experiments.run(gas, 2, loads=np.array([1.0]))

    with pytest.raises(ValueError, match="число интервалов"):
        experiments.run(gas, 0)


def test_average_uses_last_configured_tail(monkeypatch):
    monkeypatch.setattr(cfg, "TAIL", 3)
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    assert experiments.average(series) == pytest.approx(4.0)
