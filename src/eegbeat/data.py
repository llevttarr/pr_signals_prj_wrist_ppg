import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "nmedt"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"
URL = "https://stacks.stanford.edu/file/druid:jn859kj8079/"
FS = 125
START = 15
LENGTH = 240
FCZ = 5
SONGS = {
    21: ("Bonobo", "First Fires", 55.97),
    22: ("LA Priest", "Oino", 69.44),
    23: ("Daedelus", "Tiptoes", 74.26),
    24: ("Croquet Club", "Careless Love", 82.42),
    25: ("Thievery Corporation", "Lebanese Blonde", 91.46),
    26: ("Polo & Pan", "Canopee", 96.15),
    27: ("Kazy Lambist", "Doing Yoga", 108.70),
    28: ("Rufus du Sol", "Until the Sun Needs to Rise", 120.00),
    29: ("The Knife", "Silent Shout", 128.21),
    30: ("David Bowie", "The Last Thing You Should Do", 150.00),
}
EXTRA = ("TapIt.zip", "behavioralRatings.mat", "participantInfo.mat")


def song_file(sid):
    return DATA_DIR / f"song{sid}_Imputed.mat"


def download(names):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = DATA_DIR / name
        if path.exists():
            continue
        part = path.with_name(name + ".part")
        req = urllib.request.Request(URL + name, headers={"User-Agent": "eegbeat/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as fh:
            shutil.copyfileobj(r, fh)
        part.rename(path)


def eeg_subjects():
    info = sio.loadmat(DATA_DIR / "participantInfo.mat", squeeze_me=True)["participantInfo"]
    return [str(r["id"]) for r in info]


def taps():
    rows = []
    with zipfile.ZipFile(DATA_DIR / "TapIt.zip") as z:
        for name in sorted(z.namelist()):
            stem = name.split("/")[-1].removesuffix(".txt")
            if not name.endswith(".txt") or "order" in stem:
                continue
            person, song = stem.split("_")
            rows.append((f"S{person[1:]}", 20 + int(song), np.loadtxt(io.BytesIO(z.read(name)), ndmin=1)))
    return rows


def cached(sid):
    path = CACHE_DIR / f"song{sid}.npy"
    if not path.exists():
        m = sio.loadmat(song_file(sid), variable_names=[f"data{sid}", "fs"])
        assert m["fs"][0, 0] == FS, "unexpected sampling rate"
        x = m[f"data{sid}"]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"song{sid}.part.npy")
        out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float32, shape=x.shape)
        for c in range(x.shape[0]):
            out[c] = x[c]
        out.flush()
        del out
        part.rename(path)
    return path


class Song:
    def __init__(self, sid):
        self.id = sid
        self.artist, self.title, self.bpm = SONGS[sid]
        self.eeg = np.load(cached(sid), mmap_mode="r")

    @property
    def f0(self):
        return self.bpm / 60

    @property
    def segment(self):
        return np.array(self.eeg[:, START * FS:(START + LENGTH) * FS, :])

    def channel(self, ch):
        return np.array(self.eeg[ch, START * FS:(START + LENGTH) * FS, :]).T
