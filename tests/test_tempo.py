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


def test_estimators_on_beat_with_strong_second_harmonic():
    from eegbeat.tempo import ESTIMATORS, estimate, local_snr, spectrum
    fs, n = 125, 125 * 240
    t = np.arange(n) / fs
    x = np.random.default_rng(0).standard_normal(n)
    for h, amp in ((1, 0.1), (2, 0.2), (3, 0.1), (4, 0.1)):
        x = x + amp * np.sin(2 * np.pi * 1.5 * h * t)
    f, p = spectrum(x, fs)
    keep = f <= 14
    f, s = f[keep], local_snr(p[keep])
    got = {}
    for name, fn in ESTIMATORS.items():
        got[name] = float(estimate(fn(f, s)))
    assert abs(got["peak"] - 180) < 1, got
    for name in ("harmonic sum", "autocorrelation", "comb bank"):
        assert abs(got[name] - 90) < 1, got


def test_local_snr_is_flat_on_flat_spectrum_up_to_the_edges():
    from eegbeat.tempo import local_snr
    s = local_snr(np.ones(100))
    assert np.allclose(s, 1)


def test_refine_finds_tempo_between_grid_points():
    from eegbeat.tempo import local_snr, refine, spectrum
    fs, n = 125, 125 * 240
    t = np.arange(n) / fs
    x = np.random.default_rng(1).standard_normal(n)
    for h in (1, 2, 3, 4):
        x = x + 0.1 * np.sin(2 * np.pi * h * 1.5123 * t)
    f, p = spectrum(x, fs)
    keep = f <= 14
    assert abs(refine(f[keep], local_snr(p[keep]), 90.0) - 60 * 1.5123) < 0.05
