import argparse

import numpy as np
import pandas as pd

from wristppg.data import FS, download, load_all


def info():
    rows = []
    for rec in load_all():
        hr = 60 * FS / np.median(np.diff(rec.beats))
        rows.append((rec.name, rec.subject, rec.activity, rec.comment, round(rec.duration, 1), len(rec.beats), round(hr, 1), int(rec.gap.sum())))
    cols = ["record", "subject", "activity", "comment", "duration, s", "beats", "median hr, bpm", "filled wrist samples"]
    print(pd.DataFrame(rows, columns=cols).to_string(index=False))


def explore():
    raise NotImplementedError("step 1")


def reference():
    raise NotImplementedError("step 2")


def baseline():
    raise NotImplementedError("step 3")


def anc():
    raise NotImplementedError("step 4")


def track():
    raise NotImplementedError("step 5")


def evaluate():
    raise NotImplementedError("step 6")


COMMANDS = {"download": download, "info": info, "explore": explore, "reference": reference, "baseline": baseline, "anc": anc, "track": track, "evaluate": evaluate}


def main():
    parser = argparse.ArgumentParser(prog="wristppg")
    parser.add_argument("command", choices=COMMANDS)
    COMMANDS[parser.parse_args().command]()
