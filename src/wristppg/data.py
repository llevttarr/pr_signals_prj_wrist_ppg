from pathlib import Path

import numpy as np
import wfdb

FS = 256
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "wrist"
RESULTS_DIR = ROOT / "results"
ACTIVITIES = ("walk", "run", "low_resistance_bike", "high_resistance_bike")
WIN = 8
STEP = 2


def download():
    wfdb.dl_database("wrist", dl_dir=str(DATA_DIR))


def record_names():
    return sorted(p.stem for p in DATA_DIR.glob("*.hea"))


def windows(n):
    return np.arange(0, n - WIN * FS + 1, STEP * FS)


def regrid(stamps, x):
    t = np.unwrap(stamps, period=60)
    idx = np.round((t - t[0]) * FS).astype(int)
    assert np.all(np.diff(idx) > 0), "wrist stamps not increasing"
    grid = np.arange(idx[-1] + 1)
    out = np.empty((len(grid), x.shape[1]))
    for i in range(x.shape[1]):
        out[:, i] = np.interp(grid, idx, x[:, i])
    gap = np.ones(len(grid), bool)
    gap[idx] = False
    return out, gap


class Record:
    def __init__(self, name):
        self.name = name
        self.subject, self.activity = name.split("_", 1)
        rec = wfdb.read_record(DATA_DIR / name, layout="uniform")
        x = rec.signals.values
        self.comment = rec.metadata.comments[0]
        self.ecg = x[:, 0]
        wrist = x[~np.isnan(x[:, 14])]
        wrist, self.gap = regrid(wrist[:, 14], np.c_[wrist[:, 1], wrist[:, 5:11]])
        assert len(wrist) == len(self.ecg), "wrist span differs from ecg"
        self.ppg = wrist[:, 0]
        self.acc = wrist[:, 1:4]
        self.acc_wide = wrist[:, 4:7]
        self.beats = wfdb.read_annotations(DATA_DIR / name, annotator="atr").sample

    @property
    def time(self):
        return np.arange(len(self.ecg)) / FS

    @property
    def duration(self):
        return len(self.ecg) / FS


def load_all():
    recs = []
    for name in record_names():
        recs.append(Record(name))
    return recs
