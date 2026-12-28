import numpy as np

import ppg
from network import PulseCNN


def make_window(gaps):
    times = np.cumsum(gaps)
    t = np.arange(int((times[-1] + 1) * ppg.FS)) / ppg.FS
    pulses = sum(np.exp(-((t - beat) / 0.1) ** 2) for beat in times)
    return ppg.Recording(0, "test", 0, pulses, pulses).windows()[0]


def random_gaps():
    return np.random.default_rng(0).uniform(0.5, 1.1, 50)


def test_finds_every_beat():
    window = make_window(np.full(50, 0.8))
    assert abs(len(window.beats) - 30 / 0.8) <= 1


def test_irregular_beats_give_higher_numbers():
    regular, irregular = make_window(np.full(50, 0.8)), make_window(random_gaps())
    assert regular.features()["typical change"] < 0.03 < 0.1 < irregular.features()["typical change"]


def test_quality_accepts_irregular_beats_but_not_noise():
    noise = np.random.default_rng(0).normal(size=30 * ppg.FS)
    assert make_window(random_gaps()).good
    assert not ppg.Recording(0, "noise", 0, noise, noise).windows()[0].good


def test_a_found_beat_counts_only_once():
    assert ppg.count_matches(np.array([100, 110, 300]), np.array([105, 900])) == 1


def test_fill_gaps():
    assert ppg.fill_gaps([1, np.nan, 3]).tolist() == [1, 2, 3]


def test_network_learns_a_simple_difference():
    rng = np.random.default_rng(0)
    y = np.repeat([0.0, 1.0], 50)
    x = rng.normal(size=(100, 100)) * (0.05 + y[:, None])
    result = PulseCNN().fit(x[::2], y[::2], steps=100).predict(x[1::2])
    assert np.mean((result > 0.5) == y[1::2]) > 0.9
