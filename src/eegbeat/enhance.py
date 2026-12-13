import numpy as np
import scipy.linalg as sl

HARMONICS = (1, 2, 3, 4)


def covs(x, fs, f0):
    f = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    X = np.fft.rfft(x, axis=-1)
    beat = np.zeros(len(f), bool)
    for h in HARMONICS:
        beat |= np.abs(f - h * f0) <= 0.002 * h * f0 + f[1] - f[0]
    band = (f >= 0.5) & (f <= 10)
    S = np.real(X[:, beat] @ X[:, beat].conj().T)
    R = np.real(X[:, band] @ X[:, band].conj().T)
    return S, R


def pca_filter(R):
    return np.linalg.eigh(R)[1][:, -1]


def ged_filter(S, R, reg=0.01):
    R = R + reg * np.trace(R) / len(R) * np.eye(len(R))
    return sl.eigh(S, R)[1][:, -1]


def comb_response(f, f0, a):
    return (1 - a) / (1 - a * np.exp(-2j * np.pi * f / f0))


def comb_filter(x, f0, fs, a=0.9):
    f = np.fft.rfftfreq(x.shape[-1], 1 / fs)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * comb_response(f, f0, a), n=x.shape[-1], axis=-1)
