import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as ss
import scipy.stats as st

from eegbeat.data import EXTRA, FCZ, FS, LENGTH, RESULTS_DIR, SONGS, START, Song, download, eeg_subjects, song_file, taps
from eegbeat.enhance import HARMONICS, comb_filter, comb_response, covs, ged_filter, pca_filter
from eegbeat.evaluate import accuracy, tapped_tempo
from eegbeat.tempo import BPM, ESTIMATORS, estimate, harmonic_score, harmonic_snr, local_snr, refine, spectral_peak, spectrum, top_peaks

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
    keep = f <= 14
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


def covariances(songs, ref):
    assert len(songs) > 1, "spatial filters are fit on the other songs, need at least 2"
    S, R = {}, {}
    for sid in songs:
        x = Song(sid).segment
        S[sid], R[sid] = 0, 0
        for p in range(x.shape[2]):
            s, r = covs(x[:, :, p], FS, ref[sid] / 60)
            S[sid] = S[sid] + s / np.trace(r)
            R[sid] = R[sid] + r / np.trace(r)
    return S, R


def others(d, songs, sid):
    t = 0
    for k in songs:
        if k != sid:
            t = t + d[k]
    return t


def filtered(songs, S, R):
    out = {}
    for sid in songs:
        St, Rt = others(S, songs, sid), others(R, songs, sid)
        x = Song(sid).segment
        ys = {"fcz": x[FCZ].T, "pca": np.einsum("c,ctp->pt", pca_filter(Rt), x), "ged": np.einsum("c,ctp->pt", ged_filter(St, Rt), x)}
        out[sid] = {}
        for method, y in ys.items():
            out[sid][method] = np.vstack([y, y.mean(axis=0)])
    return out


def spatial(songs, ref, out, ys):
    names = eeg_subjects() + ["average"]
    rows, spec = [], {}
    for sid in songs:
        for method, y in ys[sid].items():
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
            keep = (f >= 0.5) & (f <= 11)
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
    ys = filtered(songs, *covariances(songs, ref))
    spatial(songs, ref, out, ys)
    sid = 29 if 29 in songs else songs[0]
    comb_figure(sid, ref, ys[sid]["ged"][-1], out)


def tempo(songs):
    out = RESULTS_DIR / "tempo"
    out.mkdir(parents=True, exist_ok=True)
    ref = reference()
    songs = downloaded(songs)
    ys = filtered(songs, *covariances(songs, ref))
    names = eeg_subjects() + ["average"]
    rows, curves = [], {}
    for sid in songs:
        for method in ("fcz", "ged"):
            f, s = snr_spectrum(ys[sid][method])
            for name, fn in ESTIMATORS.items():
                score = fn(f, s)
                bpm = estimate(score)
                ok1, ok2 = accuracy(bpm, ref[sid])
                if method == "ged":
                    curves[sid, name] = score[-1]
                for i, person in enumerate(names):
                    rows.append((sid, method, name, person, float(bpm[i]), round(float(bpm[i] / ref[sid]), 2), ok1[i], ok2[i]))
    est = pd.DataFrame(rows, columns=["song", "signal", "estimator", "person", "bpm", "ratio", "ok", "ok up to octave"])
    est["group"] = np.where(est["person"] == "average", "average", "1 person")
    est.to_csv(out / "estimates.csv", index=False)

    rows = []
    for (name, method, group), g in est.groupby(["estimator", "signal", "group"], sort=False):
        rows.append((name, f"{method} {group}", round(100 * g["ok"].mean()), round(100 * g["ok up to octave"].mean())))
    summary = pd.DataFrame(rows, columns=["estimator", "signal", "% ok", "% ok up to octave"])
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.pivot(index="estimator", columns="signal", values="% ok").loc[list(ESTIMATORS)].to_string())
    print(summary.pivot(index="estimator", columns="signal", values="% ok up to octave").loc[list(ESTIMATORS)].to_string())
    ratios = est[(est["signal"] == "ged") & (est["group"] == "average")].pivot(index="song", columns="estimator", values="ratio")[list(ESTIMATORS)]
    ratios.to_csv(out / "ged_average_ratio.csv")
    print(ratios.to_string())

    colors = {"fcz 1 person": "#cccccc", "ged 1 person": "#9cc3d1", "fcz average": "#777777", "ged average": COLOR}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, col in zip(axes, ("% ok", "% ok up to octave")):
        for k, sig in enumerate(colors):
            g = summary[summary["signal"] == sig].set_index("estimator").loc[list(ESTIMATORS)]
            ax.bar(np.arange(len(g)) + 0.2 * (k - 1.5), g[col], width=0.2, color=colors[sig], label=sig)
        ax.set_xticks(range(len(ESTIMATORS)), list(ESTIMATORS))
        ax.set_xlabel("estimator")
        ax.set_title("right tempo (within 4 %)" if col == "% ok" else "right up to octave (0.5x, 2x, 3x, 1/3x)", loc="left")
    axes[0].set_ylabel("songs right, %")
    axes[0].legend()
    fig.suptitle("tempo searched in 50-200 BPM, 240 s; GED fit on the other 9 songs")
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=120)
    plt.close(fig)

    lines = {"peak": "#aaaaaa", "harmonic sum": COLOR, "autocorrelation": BEAT, "comb bank": "#6a4c93"}
    fig, axes = plt.subplots(5, 2, figsize=(14, 13), sharex=True)
    for ax, sid in zip(axes.T.ravel(), songs):
        for name, c in lines.items():
            y = curves[sid, name]
            ax.plot(BPM, (y - y.min()) / (y.max() - y.min()), color=c, linewidth=0.9, label=name)
        for h in (0.5, 1, 2):
            ax.axvline(h * ref[sid], color="black", linestyle="-" if h == 1 else ":", linewidth=0.8)
        ax.set_xlim(BPM[0], BPM[-1])
        ax.set_title(f"{sid} {SONGS[sid][0]}, {ref[sid]:.1f} BPM", loc="left", fontsize=10)
        ax.set_ylabel("score, 0-1")
    for ax in axes[-1]:
        ax.set_xlabel("candidate tempo, BPM")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("GED, 20-person average; black: tapped tempo, dotted: 0.5x and 2x")
    fig.tight_layout()
    fig.savefig(out / "scores.png", dpi=110)
    plt.close(fig)


WINDOWS = (5, 10, 20, 30, 60, 120, 240)
HOP = 5
TRACK = 30


def window(songs):
    out = RESULTS_DIR / "window"
    out.mkdir(parents=True, exist_ok=True)
    ref = reference()
    songs = downloaded(songs)
    ys = filtered(songs, *covariances(songs, ref))
    rows, track = [], {}
    for sid in songs:
        for method in ("fcz", "ged"):
            for L in WINDOWS:
                for start in range(0, LENGTH - L + 1, HOP):
                    f, s = snr_spectrum(ys[sid][method][:, start * FS:(start + L) * FS])
                    for name, fn in ESTIMATORS.items():
                        score = fn(f, s)
                        ok1, ok2 = accuracy(estimate(score), ref[sid])
                        rows.append((sid, method, L, start, name, ok1[:-1].mean(), ok2[:-1].mean(), ok1[-1], ok2[-1]))
                        if method == "ged" and L == TRACK and name == "harmonic sum":
                            track[sid, start] = score[-1]
    cols = ["song", "signal", "window, s", "start, s", "estimator", "1 person ok", "1 person ok up to octave", "average ok", "average ok up to octave"]
    win = pd.DataFrame(rows, columns=cols)
    win.to_csv(out / "windows.csv", index=False)
    summary = (100 * win.groupby(["signal", "estimator", "window, s"], sort=False)[cols[5:]].mean()).round().astype(int).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    for col in cols[5:]:
        print(col)
        print(summary[summary["signal"] == "ged"].pivot(index="estimator", columns="window, s", values=col).loc[list(ESTIMATORS)].to_string())

    lines = {"peak": "#aaaaaa", "harmonic sum": COLOR, "autocorrelation": BEAT, "comb bank": "#6a4c93"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, col in zip(axes.ravel(), cols[5:]):
        for name, c in lines.items():
            g = summary[(summary["signal"] == "ged") & (summary["estimator"] == name)]
            ax.plot(g["window, s"], g[col], color=c, marker="o", label=f"ged, {name}")
        g = summary[(summary["signal"] == "fcz") & (summary["estimator"] == "harmonic sum")]
        ax.plot(g["window, s"], g[col], color="black", linestyle="--", linewidth=1, label="fcz, harmonic sum")
        ax.set_xscale("log")
        ax.set_xticks(WINDOWS, [str(L) for L in WINDOWS])
        ax.minorticks_off()
        ax.set_title(col, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("window length, s")
    for ax in axes[:, 0]:
        ax.set_ylabel("windows right, %")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"all windows of each length inside the 240 s, {HOP} s apart; resolution 1/L Hz = 60/L BPM")
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(5, 2, figsize=(14, 13), sharex=True)
    for ax, sid in zip(axes.T.ravel(), songs):
        starts = sorted(start for k, start in track if k == sid)
        img = []
        for start in starts:
            y = track[sid, start]
            img.append((y - y.min()) / (y.max() - y.min()))
        t = np.array(starts) + START + TRACK / 2
        ax.pcolormesh(t, BPM, np.array(img).T, shading="nearest", cmap="viridis")
        ax.plot(t, BPM[np.argmax(img, axis=1)], color="white", marker="o", markersize=3, linewidth=0)
        for h in (0.5, 1, 2):
            if BPM[0] <= h * ref[sid] <= BPM[-1]:
                ax.axhline(h * ref[sid], color=BEAT, linestyle="-" if h == 1 else ":", linewidth=1)
        ax.set_title(f"{sid} {SONGS[sid][0]}, {ref[sid]:.1f} BPM", loc="left", fontsize=10)
        ax.set_ylabel("tempo, BPM")
        ax.grid(False)
    for ax in axes[-1]:
        ax.set_xlabel("window centre, s in song")
    fig.suptitle(f"tempogram: GED 20-person average, harmonic sum, {TRACK} s windows; dots: estimate, orange: tapped, dotted 0.5x and 2x")
    fig.tight_layout()
    fig.savefig(out / "tempogram.png", dpi=110)
    plt.close(fig)


def ladder(out):
    base = pd.read_csv(RESULTS_DIR / "baseline" / "estimates.csv")
    est = pd.read_csv(RESULTS_DIR / "tempo" / "estimates.csv")
    base["group"] = np.where(base["person"] == "average", "average", "1 person")
    rungs = []
    for col, name in (("raw peak, bpm", "FCz, highest power\n0.5-5 Hz"), ("snr peak, bpm", "+ whitening\n(local SNR)")):
        ok1, ok2 = accuracy(base[col], base["tapped bpm"])
        rungs.append((name, base["group"], ok1, ok2))
    for signal, name, label in (("fcz", "peak", "+ search\n50-200 BPM"), ("fcz", "harmonic sum", "+ harmonic sum"), ("ged", "harmonic sum", "+ GED spatial\nfilter")):
        g = est[(est["signal"] == signal) & (est["estimator"] == name)]
        rungs.append((label, g["group"], g["ok"], g["ok up to octave"]))
    rows = []
    for label, group, ok1, ok2 in rungs:
        for gname in ("1 person", "average"):
            m = (group == gname).to_numpy()
            rows.append((label.replace("\n", " "), gname, round(100 * np.mean(np.asarray(ok1)[m])), round(100 * np.mean(np.asarray(ok2)[m]))))
    table = pd.DataFrame(rows, columns=["step", "group", "% ok", "% ok up to octave"])
    table.to_csv(out / "ladder.csv", index=False)
    print(table.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, gname in zip(axes, ("1 person", "average")):
        g = table[table["group"] == gname]
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["% ok"], width=0.4, color=COLOR, label="right tempo")
        ax.bar(x + 0.2, g["% ok up to octave"], width=0.4, color="#9cc3d1", label="right up to octave")
        ax.set_xticks(x, [r[0] for r in rungs], fontsize=8)
        ax.set_title("1 person (200 recordings)" if gname == "1 person" else "20-person average (10 songs)", loc="left")
    axes[0].set_ylabel("right, %")
    axes[0].legend()
    fig.suptitle("each processing step added in turn, 240 s, right = within 4 % of the tapped tempo")
    fig.tight_layout()
    fig.savefig(out / "ladder.png", dpi=120)
    plt.close(fig)


def people_seconds(songs, ref, ys, out):
    rng = np.random.default_rng(0)
    sizes = [1, 2, 4, 8, 12, 16, 20]
    lengths = [10, 20, 30, 60, 120, 240]
    rows = []
    for sid in songs:
        y = ys[sid]["ged"][:-1]
        for n in sizes:
            avg = []
            for _ in range(20 if n < len(y) else 1):
                avg.append(y[rng.choice(len(y), n, replace=False)].mean(axis=0))
            avg = np.array(avg)
            for L in lengths:
                parts = []
                for start in range(0, LENGTH - L + 1, HOP):
                    parts.append(avg[:, start * FS:(start + L) * FS])
                f, s = snr_spectrum(np.concatenate(parts))
                ok1, ok2 = accuracy(estimate(harmonic_score(f, s)), ref[sid])
                rows.append((sid, n, L, ok1.mean(), ok2.mean()))
    grid = pd.DataFrame(rows, columns=["song", "people", "seconds", "ok", "ok up to octave"])
    grid = (100 * grid.groupby(["people", "seconds"])[["ok", "ok up to octave"]].mean()).round().astype(int).reset_index()
    grid.to_csv(out / "people_seconds.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col in zip(axes, ("ok", "ok up to octave")):
        img = grid.pivot(index="people", columns="seconds", values=col)
        print(col)
        print(img.to_string())
        ax.imshow(img.to_numpy(), origin="lower", cmap="viridis", vmin=0, vmax=100, aspect="auto")
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                v = img.iloc[i, j]
                ax.text(j, i, str(v), ha="center", va="center", color="white" if v < 60 else "black", fontsize=9)
        ax.set_xticks(range(len(lengths)), [str(L) for L in lengths])
        ax.set_yticks(range(len(sizes)), [str(n) for n in sizes])
        ax.set_xlabel("seconds of EEG")
        ax.set_ylabel("people averaged")
        ax.set_title("right tempo, %" if col == "ok" else "right up to octave, %", loc="left")
        ax.grid(False)
    fig.suptitle("GED + harmonic sum; random groups of people, all windows 5 s apart, 10 songs")
    fig.tight_layout()
    fig.savefig(out / "people_seconds.png", dpi=120)
    plt.close(fig)


def electrodes(songs, ref, S, R, out):
    rng = np.random.default_rng(0)
    sizes = [1, 2, 4, 8, 16, 32, 64, 125]
    rows, single = [], []
    for sid in songs:
        avg = Song(sid).segment.mean(axis=2)
        f, s = snr_spectrum(avg)
        single.append(harmonic_snr(f, s, ref[sid] / 60))
        St, Rt = others(S, songs, sid), others(R, songs, sid)
        for k in sizes:
            y = []
            for _ in range(20 if k < len(avg) else 1):
                sub = np.sort(rng.choice(len(avg), k, replace=False))
                y.append(ged_filter(St[np.ix_(sub, sub)], Rt[np.ix_(sub, sub)]) @ avg[sub])
            f, s = snr_spectrum(np.array(y))
            ok1, ok2 = accuracy(estimate(harmonic_score(f, s)), ref[sid])
            rows.append((sid, k, ok1.mean(), ok2.mean()))
    table = pd.DataFrame(rows, columns=["song", "electrodes", "ok", "ok up to octave"])
    table = (100 * table.groupby("electrodes")[["ok", "ok up to octave"]].mean()).round().astype(int).reset_index()
    table.to_csv(out / "electrodes.csv", index=False)
    print(table.to_string(index=False))
    single = np.mean(single, axis=0)
    order = np.argsort(single)[::-1]
    print("best single electrodes (EGI number, beat snr):", [(f"E{i + 1}", round(float(single[i]), 1)) for i in order[:8]], f"FCz E{FCZ + 1} rank {int(np.flatnonzero(order == FCZ)[0]) + 1}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(table["electrodes"], table["ok"], color=COLOR, marker="o", label="right tempo")
    axes[0].plot(table["electrodes"], table["ok up to octave"], color="#9cc3d1", marker="o", label="right up to octave")
    axes[0].set_xscale("log")
    axes[0].set_xticks(sizes, [str(k) for k in sizes])
    axes[0].minorticks_off()
    axes[0].set_xlabel("random electrodes given to GED")
    axes[0].set_ylabel("right, %")
    axes[0].set_title("GED on k random electrodes, 20-person average, 240 s", loc="left")
    axes[0].legend()
    axes[1].bar(np.arange(len(order)), single[order], color=[BEAT if i == FCZ else COLOR for i in order], width=1)
    axes[1].set_xlabel("electrode, sorted")
    axes[1].set_ylabel("beat SNR, mean over songs")
    axes[1].set_title(f"each electrode alone, 20-person average; orange: FCz (E{FCZ + 1})", loc="left")
    fig.tight_layout()
    fig.savefig(out / "electrodes.png", dpi=120)
    plt.close(fig)


def precision(songs, ref, ys, out):
    rows = []
    for sid in songs:
        f, s = snr_spectrum(ys[sid]["ged"][-1])
        bpm = estimate(harmonic_score(f, s))
        bpm = refine(f, s, bpm * 2.0 ** np.round(np.log2(SONGS[sid][2] / bpm)))
        rows.append((sid, SONGS[sid][2], ref[sid], round(float(bpm), 2), round(100 * (bpm / SONGS[sid][2] - 1), 2), round(100 * (bpm / ref[sid] - 1), 2)))
    table = pd.DataFrame(rows, columns=["song", "table bpm", "tapped bpm", "eeg bpm", "eeg vs table, %", "eeg vs tapped, %"])
    table.to_csv(out / "precision.csv", index=False)
    print(table.to_string(index=False))


def octave(songs, ref, ys, out):
    tap = pd.read_csv(RESULTS_DIR / "truth" / "taps.csv")
    tap = tap[tap["in eeg"]].set_index(["song", "person"])
    names = eeg_subjects()
    rows = []
    for sid in songs:
        f, s = snr_spectrum(ys[sid]["ged"][:-1])
        one = harmonic_snr(f, s, ref[sid] / 60, (1,))
        two = harmonic_snr(f, s, 2 * ref[sid] / 60, (1,))
        for i, person in enumerate(names):
            if (sid, person) in tap.index:
                rows.append((sid, person, int(tap.loc[(sid, person), "octave"]), round(float(one[i]), 2), round(float(two[i]), 2)))
    per = pd.DataFrame(rows, columns=["song", "person", "tapped octave", "snr at 1x", "snr at 2x"])
    per["log2 2x / 1x"] = np.log2(per["snr at 2x"] / per["snr at 1x"])
    per["vs song median"] = per["log2 2x / 1x"] - per.groupby("song")["log2 2x / 1x"].transform("median")
    per.to_csv(out / "octave.csv", index=False)
    both = []
    for sid, g in per.groupby("song"):
        if (g["tapped octave"] == 0).sum() >= 2 and (g["tapped octave"] == 1).sum() >= 2:
            both.append(sid)
    g = per[per["song"].isin(both) & per["tapped octave"].isin([0, 1])]
    a, b = g[g["tapped octave"] == 1]["vs song median"], g[g["tapped octave"] == 0]["vs song median"]
    test = st.mannwhitneyu(a, b, alternative="greater")
    print(f"songs with at least 2 people tapping 1x and 2x: {both}; 2x tappers n={len(a)}, 1x tappers n={len(b)}")
    print(f"median log2(SNR 2x / SNR 1x) vs song median: 2x tappers {a.median():.2f}, 1x tappers {b.median():.2f}, one-sided Mann-Whitney p = {test.pvalue:.3f}")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, sid in enumerate(both):
        for o, c in ((0, "#aaaaaa"), (1, BEAT)):
            v = g[(g["song"] == sid) & (g["tapped octave"] == o)]["log2 2x / 1x"]
            ax.scatter(np.full(len(v), k + (0.15 if o else -0.15)) + np.linspace(-0.08, 0.08, len(v)), v, s=18, color=c, label=("tapped 2x" if o else "tapped 1x") if k == 0 else None)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(both)), [str(s) for s in both])
    ax.set_xlabel("song")
    ax.set_ylabel("log2(SNR at 2x / SNR at 1x)")
    ax.set_title(f"each dot one person's EEG (GED); one-sided Mann-Whitney within songs p = {test.pvalue:.2f}", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "octave.png", dpi=120)
    plt.close(fig)


def evaluate(songs):
    out = RESULTS_DIR / "evaluate"
    out.mkdir(parents=True, exist_ok=True)
    ref = reference()
    songs = downloaded(songs)
    ladder(out)
    S, R = covariances(songs, ref)
    ys = filtered(songs, S, R)
    people_seconds(songs, ref, ys, out)
    electrodes(songs, ref, S, R, out)
    precision(songs, ref, ys, out)
    octave(songs, ref, ys, out)


COMMANDS = {"download": get, "info": info, "explore": explore, "truth": truth, "baseline": baseline, "enhance": enhance, "tempo": tempo, "window": window, "evaluate": evaluate}


def main():
    parser = argparse.ArgumentParser(prog="eegbeat")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("songs", nargs="*", type=int)
    args = parser.parse_args()
    COMMANDS[args.command](args.songs)
