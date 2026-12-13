import numpy as np
import pytest

import theory


def test_poisson_temperature_tracks_volume_ratio():
    volume = np.array([1.0, 0.8, 0.5])

    result = theory.poisson(volume, v0=1.0, t0=300.0)
    expected = 300.0 * (1.0 / volume) ** (5 / 3 - 1)

    assert result == pytest.approx(expected)


def test_final_state_consistent_with_ideal_gas():
    n = 100
    volume, temperature = theory.final_state(
        n=n,
        v0=1.0,
        t0=300.0,
        load=2.0,
    )

    assert volume > 0
    assert temperature == pytest.approx(2.0 * volume / (n * 1.380649e-23))


def test_sound_speed_matches_adiabatic_formula():
    temperature = 300.0
    from config import GAMMA, K, MASS

    expected = np.sqrt(GAMMA * K * temperature / MASS)

    assert theory.sound_speed(temperature) == pytest.approx(expected)
