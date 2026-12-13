import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as ss

from eegbeat.data import EXTRA, FCZ, FS, RESULTS_DIR, SONGS, Song, download, eeg_subjects, song_file, taps
from eegbeat.evaluate import tapped_tempo
from eegbeat.tempo import local_snr, spectrum, top_peaks

matplotlib.use("Agg")
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
COLOR = "#1f6f8b"
BEAT = "#c1660b"
HARMONICS = (0.5, 1, 2, 4, 8)


def get(songs):
    names = []
    for sid in songs or SONGS:
        names.append(song_file(sid).name)
    download(list(EXTRA) + names)


def info(songs):
    rows = []
    for sid, (artist, title, bpm) in SONGS.items():
        rows.append((sid, artist, title, bpm, round(bpm / 60, 4), song_file(sid).exists()))
    print(pd.DataFrame(rows, columns=["id", "artist", "title", "bpm", "beat, Hz", "downloaded"]).to_string(index=False))


def downloaded(songs):
    out = []
    for sid in songs or SONGS:
        if song_file(sid).exists():
            out.append(sid)
    return out


def beat_lines(ax, f0, hi):
    for h in HARMONICS:
        if h * f0 <= hi:
            ax.axvline(h * f0, color=BEAT, linestyle="--", linewidth=0.8)


def explore(songs):
    out = RESULTS_DIR / "explore"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in downloaded(songs):
        song = Song(sid)
        x = song.segment
        one, avg = x[FCZ, :, 0], x[FCZ].mean(axis=1)
        t = np.arange(10 * FS) / FS

        fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        axes[0].plot(t, one[:len(t)], color=COLOR, linewidth=0.8)
        axes[0].set_title("1 person, FCz", loc="left")
        axes[1].plot(t, avg[:len(t)], color=COLOR, linewidth=0.8)
        axes[1].set_title("20-person average, FCz", loc="left")
        for ax in axes:
            ax.set_ylabel("uV")
        axes[1].set_xlabel("time from 0:15, s")
        fig.tight_layout()
        fig.savefig(out / f"traces_{sid}.png", dpi=120)
        plt.close(fig)

        f, p_one = spectrum(one, FS)
        p_avg = spectrum(avg, FS)[1]
        s_one, s_avg = local_snr(p_one), local_snr(p_avg)
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True)
        keep = (f >= 0.3) & (f <= 10)
        for ax, s, title in zip(axes, (s_one, s_avg), ("1 person, FCz", "20-person average, FCz")):
            ax.plot(f[keep], s[keep], color=COLOR, linewidth=0.8)
            beat_lines(ax, song.f0, 10)
            ax.set_title(title, loc="left")
            ax.set_ylabel("local SNR")
        axes[1].set_xlabel("frequency, Hz")
        fig.suptitle(f"{song.artist}, {song.bpm} BPM ({song.f0:.3f} Hz), dashed: 0.5x-8x beat")
        fig.tight_layout()
        fig.savefig(out / f"spectra_{sid}.png", dpi=120)
        plt.close(fig)

        fs_, ts, sxx = ss.spectrogram(avg, FS, nperseg=60 * FS, noverlap=55 * FS)
        band = (fs_ >= 0.3) & (fs_ <= 10)
        fig, ax = plt.subplots(figsize=(12, 4))
        mesh = ax.pcolormesh(ts + 15, fs_[band], local_snr(sxx.T).T[band], shading="auto", cmap="viridis", vmax=20)
        fig.colorbar(mesh, ax=ax, label="local SNR")
        ax.set_xlabel("time in song, s")
        ax.set_ylabel("frequency, Hz")
        ax.set_title("20-person average, FCz, 60 s windows", loc="left")
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(out / f"spectrogram_{sid}.png", dpi=120)
        plt.close(fig)

        for k in top_peaks(f, s_avg, 0.3, 10, 6):
            rows.append((sid, song.bpm, round(float(f[k]), 3), round(float(s_avg[k]), 1), round(float(s_one[k]), 1), round(float(f[k] / song.f0), 3)))
    cols = ["song", "table bpm", "peak, Hz", "snr avg", "snr 1 person", "peak / beat"]
    table = pd.DataFrame(rows, columns=cols)
    table.to_csv(out / "peaks.csv", index=False)
    print(table.to_string(index=False))


def truth(songs):
    out = RESULTS_DIR / "truth"
    out.mkdir(parents=True, exist_ok=True)
    in_eeg = set(eeg_subjects())
    rows = []
    for person, sid, t in taps():
        if songs and sid not in songs:
            continue
        bpm = tapped_tempo(t)
        ratio = bpm / SONGS[sid][2]
        rows.append((person, sid, person in in_eeg, len(t), round(bpm, 2), round(ratio, 3), int(np.round(np.log2(ratio)))))
    per = pd.DataFrame(rows, columns=["person", "song", "in eeg", "taps", "tapped bpm", "ratio", "octave"])
    per.to_csv(out / "taps.csv", index=False)

    rows = []
    for sid, g in per.groupby("song"):
        g = g[g["in eeg"]]
        same = g["tapped bpm"] / 2.0 ** g["octave"]
        share = g["octave"].value_counts(normalize=True)
        rows.append((sid, SONGS[sid][2], round(same.median(), 2), round(100 * (same.median() / SONGS[sid][2] - 1), 2), round(same.std(), 2), int(100 * share.get(-1, 0)), int(100 * share.get(0, 0)), int(100 * share.get(1, 0))))
    cols = ["song", "table bpm", "tapped bpm", "diff, %", "spread, bpm", "% at 0.5x", "% at 1x", "% at 2x"]
    table = pd.DataFrame(rows, columns=cols)
    table.to_csv(out / "songs.csv", index=False)
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(12, 4))
    for i, (sid, g) in enumerate(per[per["in eeg"]].groupby("song")):
        ax.scatter(np.full(len(g), i) + np.linspace(-0.2, 0.2, len(g)), g["tapped bpm"], s=12, color=COLOR)
        for h in (0.5, 1, 2):
            ax.hlines(h * SONGS[sid][2], i - 0.35, i + 0.35, color=BEAT, linestyle="--" if h != 1 else "-", linewidth=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(table)), [str(s) for s in table["song"]])
    ax.set_xlabel("song")
    ax.set_ylabel("tapped tempo, BPM")
    ax.set_title("each dot one person; lines: table tempo, dashed 0.5x and 2x", loc="left")
    fig.tight_layout()
    fig.savefig(out / "tapped.png", dpi=120)
    plt.close(fig)


def todo(step):
    def run(songs):
        raise NotImplementedError(f"step {step}")
    return run


COMMANDS = {"download": get, "info": info, "explore": explore, "truth": truth, "baseline": todo(3), "enhance": todo(4), "tempo": todo(5), "window": todo(6), "evaluate": todo(7)}


def main():
    parser = argparse.ArgumentParser(prog="eegbeat")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("songs", nargs="*", type=int)
    args = parser.parse_args()
    COMMANDS[args.command](args.songs)
