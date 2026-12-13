import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as ss

from eegbeat.data import EXTRA, FCZ, FS, RESULTS_DIR, SONGS, Song, download, eeg_subjects, song_file, taps
from eegbeat.enhance import HARMONICS, comb_filter, comb_response, covs, ged_filter, pca_filter
from eegbeat.evaluate import accuracy, tapped_tempo
from eegbeat.tempo import harmonic_snr, local_snr, spectral_peak, spectrum, top_peaks

matplotlib.use("Agg")
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
COLOR = "#1f6f8b"
BEAT = "#c1660b"
LINES = (0.5, 1, 2, 4, 8)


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
    for h in LINES:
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


def reference():
    return pd.read_csv(RESULTS_DIR / "truth" / "songs.csv", index_col="song")["tapped bpm"]


def baseline(songs):
    out = RESULTS_DIR / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    ref = reference()
    names = eeg_subjects() + ["average"]
    rows = []
    for sid in downloaded(songs):
        x = Song(sid).channel(FCZ)
        x = np.vstack([x, x.mean(axis=0)])
        raw = 60 * spectral_peak(x, FS, whiten=False)
        snr = 60 * spectral_peak(x, FS)
        for name, a, b in zip(names, raw, snr):
            rows.append((sid, name, ref[sid], round(float(a), 2), round(float(b), 2)))
    est = pd.DataFrame(rows, columns=["song", "person", "tapped bpm", "raw peak, bpm", "snr peak, bpm"])
    est["raw ok"] = accuracy(est["raw peak, bpm"], est["tapped bpm"])[0]
    est["snr ok"], est["snr ok up to octave"] = accuracy(est["snr peak, bpm"], est["tapped bpm"])
    est.to_csv(out / "estimates.csv", index=False)

    rows = []
    for sid, g in est.groupby("song"):
        one, avg = g[g["person"] != "average"], g[g["person"] == "average"].iloc[0]
        rows.append((sid, ref[sid], int(100 * one["raw ok"].mean()), int(100 * one["snr ok"].mean()), int(100 * one["snr ok up to octave"].mean()), avg["snr peak, bpm"], round(avg["snr peak, bpm"] / ref[sid], 2)))
    cols = ["song", "tapped bpm", "% raw ok", "% snr ok", "% snr ok up to octave", "average snr peak, bpm", "average / tapped"]
    table = pd.DataFrame(rows, columns=cols)
    table.to_csv(out / "songs.csv", index=False)
    print(table.to_string(index=False))
    one = est[est["person"] != "average"]
    print(f"1 person, all songs: raw {100 * one['raw ok'].mean():.0f} %, snr {100 * one['snr ok'].mean():.0f} %, snr up to octave {100 * one['snr ok up to octave'].mean():.0f} %")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, col, title in zip(axes, ("raw peak, bpm", "snr peak, bpm"), ("highest power", "highest local SNR")):
        for i, (sid, g) in enumerate(est.groupby("song")):
            one, avg = g[g["person"] != "average"], g[g["person"] == "average"]
            ax.scatter(np.full(len(one), i) + np.linspace(-0.2, 0.2, len(one)), one[col] / ref[sid], s=12, color=COLOR)
            ax.scatter([i], avg[col] / ref[sid], s=60, marker="D", color=BEAT, zorder=3)
        for h in (0.5, 1, 2, 3, 4):
            ax.axhline(h, color="gray", linestyle="-" if h == 1 else "--", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_yticks([0.25, 0.5, 1, 2, 3, 4], ["0.25", "0.5", "1", "2", "3", "4"])
        ax.minorticks_off()
        ax.set_xticks(range(len(table)), [str(s) for s in table["song"]])
        ax.set_xlabel("song")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("estimate / tapped tempo")
    fig.suptitle("FCz, 240 s, peak in 0.5-5 Hz; dots: 1 person, diamond: 20-person average")
    fig.tight_layout()
    fig.savefig(out / "ratio.png", dpi=120)
    plt.close(fig)


def snr_spectrum(x):
    f, p = spectrum(x, FS)
    keep = f <= 11
    return f[keep], local_snr(p[..., keep])


def averaging(songs, ref, out):
    rng = np.random.default_rng(0)
    sizes = [1, 2, 4, 8, 12, 16, 20]
    noise = np.zeros((len(songs), len(sizes)))
    snr = np.zeros((len(songs), len(sizes)))
    for i, sid in enumerate(songs):
        x = Song(sid).channel(FCZ)
        for j, n in enumerate(sizes):
            avg = []
            for _ in range(30):
                avg.append(x[rng.choice(len(x), n, replace=False)].mean(axis=0))
            avg = np.array(avg)
            f, p = spectrum(avg, FS)
            band = (f >= 0.5) & (f <= 5)
            noise[i, j] = np.median(np.sqrt(np.median(p[:, band], axis=-1)))
            f, s = snr_spectrum(avg)
            snr[i, j] = np.median(harmonic_snr(f, s, ref[sid] / 60))
    noise = noise / noise[:, :1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, y, title in zip(axes, (noise, snr), ("noise floor 0.5-5 Hz, relative to 1 person", "beat SNR (mean local SNR at 1x-4x beat)")):
        for row in y:
            ax.plot(sizes, row, color=COLOR, alpha=0.3, linewidth=1)
        ax.plot(sizes, np.median(y, axis=0), color=COLOR, linewidth=2.5, marker="o", label="median over songs")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("people averaged")
        ax.set_title(title, loc="left")
    axes[0].plot(sizes, 1 / np.sqrt(sizes), color=BEAT, linestyle="--", label="1 / sqrt(N)")
    axes[0].set_ylabel("amplitude ratio")
    axes[1].set_ylabel("local SNR")
    axes[0].legend()
    axes[1].legend()
    fig.suptitle("FCz, 240 s, 30 random groups per size; thin lines: songs")
    fig.tight_layout()
    fig.savefig(out / "averaging.png", dpi=120)
    plt.close(fig)
    table = pd.DataFrame({"people": sizes, "noise vs 1 person": np.round(np.median(noise, axis=0), 3), "1 / sqrt(N)": np.round(1 / np.sqrt(sizes), 3), "beat snr": np.round(np.median(snr, axis=0), 2)})
    table.to_csv(out / "averaging.csv", index=False)
    print(table.to_string(index=False))


def spatial(songs, ref, out):
    assert len(songs) > 1, "spatial filters are fit on the other songs, need at least 2"
    S, R = {}, {}
    for sid in songs:
        x = Song(sid).segment
        S[sid], R[sid] = 0, 0
        for p in range(x.shape[2]):
            s, r = covs(x[:, :, p], FS, ref[sid] / 60)
            S[sid] = S[sid] + s / np.trace(r)
            R[sid] = R[sid] + r / np.trace(r)

    names = eeg_subjects() + ["average"]
    rows, spec, trace = [], {}, {}
    for sid in songs:
        St, Rt = 0, 0
        for k in songs:
            if k != sid:
                St, Rt = St + S[k], Rt + R[k]
        x = Song(sid).segment
        ys = {"fcz": x[FCZ].T, "pca": np.einsum("c,ctp->pt", pca_filter(Rt), x), "ged": np.einsum("c,ctp->pt", ged_filter(St, Rt), x)}
        trace[sid] = ys["ged"].mean(axis=0)
        for method, y in ys.items():
            y = np.vstack([y, y.mean(axis=0)])
            f, s = snr_spectrum(y)
            spec[sid, method] = (f, s[-1])
            bpm = 60 * spectral_peak(y, FS)
            ok1, ok2 = accuracy(bpm, ref[sid])
            hs = harmonic_snr(f, s, ref[sid] / 60)
            for i, person in enumerate(names):
                rows.append((sid, method, person, round(float(bpm[i]), 2), round(float(hs[i]), 2), ok1[i], ok2[i]))
    est = pd.DataFrame(rows, columns=["song", "method", "person", "snr peak, bpm", "beat snr", "ok", "ok up to octave"])
    est.to_csv(out / "estimates.csv", index=False)

    rows = []
    for (sid, method), g in est.groupby(["song", "method"], sort=False):
        one, avg = g[g["person"] != "average"], g[g["person"] == "average"].iloc[0]
        rows.append((sid, method, int(100 * one["ok"].mean()), int(100 * one["ok up to octave"].mean()), round(one["beat snr"].median(), 2), round(avg["snr peak, bpm"] / ref[sid], 2), avg["beat snr"]))
    cols = ["song", "method", "% 1 person ok", "% 1 person ok up to octave", "1 person beat snr", "average / tapped", "average beat snr"]
    table = pd.DataFrame(rows, columns=cols)
    table.to_csv(out / "songs.csv", index=False)
    print(table.to_string(index=False))
    rows = []
    for method, g in table.groupby("method", sort=False):
        right = (np.abs(g["average / tapped"] - 1) <= 0.04).sum()
        rows.append((method, round(g["% 1 person ok"].mean()), round(g["% 1 person ok up to octave"].mean()), round(g["1 person beat snr"].median(), 2), f"{right}/{len(g)}", round(g["average beat snr"].median(), 2)))
    summary = pd.DataFrame(rows, columns=["method", "% 1 person ok", "% 1 person ok up to octave", "1 person beat snr", "average ok", "average beat snr"])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))

    colors = {"fcz": "#aaaaaa", "pca": BEAT, "ged": COLOR}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, col, title in zip(axes, ("1 person beat snr", "average beat snr"), ("1 person (median)", "20-person average")):
        for k, method in enumerate(colors):
            g = table[table["method"] == method]
            ax.bar(np.arange(len(g)) + 0.27 * (k - 1), g[col], width=0.27, color=colors[method], label=method)
        ax.set_yscale("log")
        ax.set_xticks(range(len(songs)), [str(s) for s in songs])
        ax.set_xlabel("song")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("beat SNR (mean local SNR at 1x-4x)")
    axes[0].legend()
    fig.suptitle("filters fit on the other 9 songs")
    fig.tight_layout()
    fig.savefig(out / "methods.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(5, 2, figsize=(14, 13), sharex=True)
    for ax, sid in zip(axes.T.ravel(), songs):
        for method in ("ged", "fcz"):
            f, s = spec[sid, method]
            keep = f >= 0.5
            ax.plot(f[keep], s[keep], color=colors[method], linewidth=0.8, label=method)
        for h in HARMONICS:
            ax.axvline(h * ref[sid] / 60, color=BEAT, linestyle="--", linewidth=0.6)
        ax.set_title(f"{sid} {SONGS[sid][0]}, {ref[sid]:.1f} BPM", loc="left", fontsize=10)
        ax.set_ylabel("local SNR")
    for ax in axes[-1]:
        ax.set_xlabel("frequency, Hz")
    axes[0, 0].legend()
    fig.suptitle("20-person average, FCz vs GED filter; dashed: 1x-4x tapped tempo")
    fig.tight_layout()
    fig.savefig(out / "spectra.png", dpi=110)
    plt.close(fig)
    return trace


def comb_figure(sid, ref, trace, out):
    f0 = ref[sid] / 60
    f = np.linspace(0, 10, 4000)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for a, c in ((0.9, COLOR), (0.98, BEAT)):
        axes[0].plot(f, 20 * np.log10(np.abs(comb_response(f, f0, a))), color=c, linewidth=1, label=f"a = {a}")
    axes[0].set_xlabel("frequency, Hz")
    axes[0].set_ylabel("gain, dB")
    axes[0].set_title(f"comb filter y[n] = (1 - a) x[n] + a y[n - fs/f0], f0 = {f0:.3f} Hz", loc="left")
    axes[0].legend()
    t = np.arange(10 * FS) / FS
    y = comb_filter(trace, f0, FS)
    axes[1].plot(t, trace[:len(t)] / trace.std(), color="#aaaaaa", linewidth=0.8, label="GED, 20-person average")
    axes[1].plot(t, y[:len(t)] / y.std(), color=COLOR, linewidth=1.2, label="after comb, a = 0.9")
    for b in np.arange(0, 10, 1 / f0):
        axes[1].axvline(b, color=BEAT, linestyle="--", linewidth=0.5)
    axes[1].set_xlabel("time from 0:15, s")
    axes[1].set_ylabel("z-score")
    axes[1].set_title(f"{sid} {SONGS[sid][0]}; dashed: beat period", loc="left")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "comb.png", dpi=120)
    plt.close(fig)


def enhance(songs):
    out = RESULTS_DIR / "enhance"
    out.mkdir(parents=True, exist_ok=True)
    ref = reference()
    songs = downloaded(songs)
    averaging(songs, ref, out)
    trace = spatial(songs, ref, out)
    sid = 29 if 29 in songs else songs[0]
    comb_figure(sid, ref, trace[sid], out)


def todo(step):
    def run(songs):
        raise NotImplementedError(f"step {step}")
    return run


COMMANDS = {"download": get, "info": info, "explore": explore, "truth": truth, "baseline": baseline, "enhance": enhance, "tempo": todo(5), "window": todo(6), "evaluate": todo(7)}


def main():
    parser = argparse.ArgumentParser(prog="eegbeat")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("songs", nargs="*", type=int)
    args = parser.parse_args()
    COMMANDS[args.command](args.songs)
