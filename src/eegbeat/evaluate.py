import numpy as np


def tapped_tempo(taps):
    med = np.median(np.diff(taps))
    taps = taps[np.r_[True, np.diff(taps) > 0.5 * med]]
    n = np.r_[0, np.cumsum(np.round(np.diff(taps) / med))]
    return 60 / np.polyfit(n, taps, 1)[0]


def accuracy(est, ref, tol=0.04):
    r = np.asarray(est) / np.asarray(ref)
    acc1 = np.abs(r - 1) <= tol
    acc2 = acc1.copy()
    for m in (1 / 3, 1 / 2, 2, 3):
        acc2 |= np.abs(r / m - 1) <= tol
    return acc1, acc2
