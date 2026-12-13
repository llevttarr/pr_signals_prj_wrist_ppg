import numpy as np

from eegbeat.evaluate import accuracy
from eegbeat.tempo import spectral_peak


def test_spectral_peak_finds_beat_under_1_over_f_noise():
    fs, n = 125, 125 * 120
    rng = np.random.default_rng(0)
    noise = np.cumsum(rng.standard_normal(n))
    x = noise - noise.mean() + np.sin(2 * np.pi * 2.0 * np.arange(n) / fs)
    assert abs(spectral_peak(x, fs) - 2.0) < 0.02
    assert spectral_peak(x, fs, whiten=False) < 1


def test_accuracy_with_octaves():
    acc1, acc2 = accuracy([120, 123, 60, 240, 90, 130], 120)
    assert list(acc1) == [True, True, False, False, False, False]
    assert list(acc2) == [True, True, True, True, False, False]
