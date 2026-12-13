import numpy as np

from eegbeat.enhance import comb_response, covs, ged_filter


def test_comb_response_peaks_on_harmonics():
    f0, a = 2.0, 0.9
    peaks = np.abs(comb_response(np.array([2.0, 4.0, 6.0]), f0, a))
    dips = np.abs(comb_response(np.array([1.0, 3.0, 5.0]), f0, a))
    assert np.allclose(peaks, 1)
    assert np.allclose(dips, (1 - a) / (1 + a))


def test_ged_finds_planted_beat_source():
    fs, n, ch = 125, 125 * 60, 8
    rng = np.random.default_rng(0)
    t = np.arange(n) / fs
    pattern = rng.standard_normal(ch)
    x = 5 * rng.standard_normal((ch, n)) + np.outer(pattern, np.sin(2 * np.pi * 2.0 * t))
    w = ged_filter(*covs(x, fs, 2.0))
    a = covs(x, fs, 2.0)[1] @ w
    assert abs(np.corrcoef(a, pattern)[0, 1]) > 0.95
