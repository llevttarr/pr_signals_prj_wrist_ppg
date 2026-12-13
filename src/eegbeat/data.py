import urllib.request
from pathlib import Path

import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "nmedt"
RESULTS_DIR = ROOT / "results"
URL = "https://stacks.stanford.edu/file/druid:jn859kj8079/"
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
        urllib.request.urlretrieve(URL + name, part)
        part.rename(path)


class Song:
    def __init__(self, sid):
        self.id = sid
        self.artist, self.title, self.bpm = SONGS[sid]
        m = sio.loadmat(song_file(sid))
        self.eeg = m[f"data{sid}"]
        self.fs = float(m["fs"][0, 0])
        self.subjects = [s[0] for s in m[f"subs{sid}"][0]]

    @property
    def f0(self):
        return self.bpm / 60
