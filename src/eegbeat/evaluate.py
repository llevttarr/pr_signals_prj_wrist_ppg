import numpy as np


def tapped_tempo(taps):
    med = np.median(np.diff(taps))
    taps = taps[np.r_[True, np.diff(taps) > 0.5 * med]]
    n = np.r_[0, np.cumsum(np.round(np.diff(taps) / med))]
    return 60 / np.polyfit(n, taps, 1)[0]


def accuracy(est, ref):
    raise NotImplementedError("step 7")
