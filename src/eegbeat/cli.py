import argparse

import pandas as pd

from eegbeat.data import EXTRA, SONGS, download, song_file


def get(songs):
    names = []
    for sid in songs or SONGS:
        names.append(song_file(sid).name)
    download(names + list(EXTRA))


def info(songs):
    rows = []
    for sid, (artist, title, bpm) in SONGS.items():
        rows.append((sid, artist, title, bpm, round(bpm / 60, 4), song_file(sid).exists()))
    print(pd.DataFrame(rows, columns=["id", "artist", "title", "bpm", "beat, Hz", "downloaded"]).to_string(index=False))


def todo(step):
    def run(songs):
        raise NotImplementedError(f"step {step}")
    return run


COMMANDS = {"download": get, "info": info, "explore": todo(1), "truth": todo(2), "baseline": todo(3), "enhance": todo(4), "tempo": todo(5), "window": todo(6), "evaluate": todo(7)}


def main():
    parser = argparse.ArgumentParser(prog="eegbeat")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("songs", nargs="*", type=int)
    args = parser.parse_args()
    COMMANDS[args.command](args.songs)
