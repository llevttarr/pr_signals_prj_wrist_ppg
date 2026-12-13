import numpy as np

from eegbeat.data import SONGS


def test_songs_sorted_by_tempo():
    bpm = [SONGS[sid][2] for sid in sorted(SONGS)]
    assert len(bpm) == 10 and np.all(np.diff(bpm) > 0)


def test_tapped_tempo_skips_missed_and_double_taps():
    from eegbeat.evaluate import tapped_tempo
    t = np.arange(30) * 0.5 + 0.01 * np.random.default_rng(0).standard_normal(30)
    t = np.sort(np.r_[np.delete(t, 10), t[20] + 0.03])
    assert abs(tapped_tempo(t) - 120) < 0.5
