import numpy as np

from eegbeat.data import SONGS


def test_songs_sorted_by_tempo():
    bpm = [SONGS[sid][2] for sid in sorted(SONGS)]
    assert len(bpm) == 10 and np.all(np.diff(bpm) > 0)
