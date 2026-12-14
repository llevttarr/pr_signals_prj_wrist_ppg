import functools

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from eegbeat.enhance import comb_response

BPM = np.round(np.arange(50, 200.01, 0.1), 1)


def spectrum(x, fs):
    p = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    return np.fft.rfftfreq(x.shape[-1], 1 / fs), p


def local_snr(p, near=4, far=25):
    out = np.zeros_like(p)
    n = p.shape[-1]
    if n > 2 * far:
        cols = np.r_[0:far - near, far + near + 1:2 * far + 1]
        win = sliding_window_view(p, 2 * far + 1, axis=-1)[..., cols]
        out[..., far:n - far] = p[..., far:n - far] / np.median(win, axis=-1)
    for k in sorted(set(range(min(far, n))) | set(range(max(n - far, 0), n))):
        nb = np.r_[max(k - far, 0):max(k - near, 0), k + near + 1:min(k + far + 1, n)]
        out[..., k] = p[..., k] / np.median(p[..., nb], axis=-1)
    return out


def top_peaks(f, s, lo, hi, n):
    band = np.flatnonzero((f >= lo) & (f <= hi))
    picked = []
    for k in band[np.argsort(s[band])[::-1]]:
        if all(abs(k - j) > 4 for j in picked):
            picked.append(k)
        if len(picked) == n:
            break
    return picked


def harmonic_snr(f, s, f0, hs=(1, 2, 3, 4)):
    df, n = f[1] - f[0], s.shape[-1]
    s = np.concatenate([s, s[..., -1:]], axis=-1)
    out = 0
    for h in hs:
        fq = h * np.atleast_1d(f0)
        lo = np.clip(np.ceil((0.998 * fq - df - f[0]) / df), 0, n - 1).astype(int)
        hi = np.clip(np.floor((1.002 * fq + df - f[0]) / df) + 1, lo + 1, n).astype(int)
        out = out + np.maximum.reduceat(s, np.ravel(np.column_stack([lo, hi])), axis=-1)[..., ::2]
    out = out / len(hs)
    return out if np.ndim(f0) else out[..., 0]


def spectral_peak(x, fs, whiten=True, lo=0.5, hi=5):
    f, p = spectrum(x, fs)
    keep = f <= hi + 1
    f, p = f[keep], p[..., keep]
    if whiten:
        p = local_snr(p)
    band = (f >= lo) & (f <= hi)
    return f[band][np.argmax(p[..., band], axis=-1)]


def scan(f, s, hs):
    return harmonic_snr(f, s, BPM / 60, hs)


def peak_score(f, s):
    return scan(f, s, (1,))


def harmonic_score(f, s):
    return scan(f, s, (1, 2, 3, 4))


@functools.cache
def cosines(n, df):
    f = np.arange(n) * df
    band = (f >= 0.5) & (f <= 10)
    return band, np.cos(2 * np.pi * np.outer(f[band], 60 / BPM))


def autocorr_score(f, s):
    band, c = cosines(len(f), f[1] - f[0])
    s = s[..., band] - s[..., band].mean(axis=-1, keepdims=True)
    return s @ c


@functools.cache
def comb_gains(n, df, a):
    f = np.arange(n) * df
    band = (f >= 0.5) & (f <= 10)
    g = np.abs(comb_response(f[band][:, None], BPM / 60, a)) ** 2
    return band, g, g.sum(axis=0)


def comb_score(f, s, a=0.98):
    band, g, total = comb_gains(len(f), f[1] - f[0], a)
    return s[..., band] @ g / total


ESTIMATORS = {"peak": peak_score, "harmonic sum": harmonic_score, "autocorrelation": autocorr_score, "comb bank": comb_score}


def estimate(score):
    return BPM[np.argmax(score, axis=-1)]


def refine(f, s, bpm, hs=(1, 2, 3, 4)):
    c = bpm * np.linspace(0.99, 1.01, 2001)
    score = 0
    for h in hs:
        k = np.clip(np.round((h * c / 60 - f[0]) / (f[1] - f[0])).astype(int), 0, len(f) - 1)
        score = score + s[k]
    return c[score == score.max()].mean()
