import numpy as np


def spectrum(x, fs):
    p = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    return np.fft.rfftfreq(x.shape[-1], 1 / fs), p


def local_snr(p, near=4, far=25):
    out = np.zeros_like(p)
    for k in range(far, p.shape[-1] - far):
        nb = np.r_[k - far:k - near, k + near + 1:k + far + 1]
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


def spectral_peak(x, fs):
    raise NotImplementedError("step 3")


def harmonic_sum(x, fs):
    raise NotImplementedError("step 5")


def autocorr_tempo(x, fs):
    raise NotImplementedError("step 5")


def comb_bank(x, fs):
    raise NotImplementedError("step 5")
