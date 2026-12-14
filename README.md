# Signal processing semester project

Extraction of musical tempo from the EEG of people listening to songs, using averaging, spatial
filtering, and spectral/autocorrelation analysis to find the beat in brain signals.

Data: NMED-T, Naturalistic Music EEG Dataset - Tempo (https://purl.stanford.edu/jn859kj8079).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m eegbeat download 21 29   # two songs, 0.7 GB each; no ids = all 10 (7 GB)
```

## Usage

```bash
PYTHONPATH=src .venv/bin/python -m eegbeat info       # songs, tempos, what is downloaded
PYTHONPATH=src .venv/bin/python -m eegbeat explore    # step 1
PYTHONPATH=src .venv/bin/python -m eegbeat truth      # step 2
PYTHONPATH=src .venv/bin/python -m eegbeat baseline   # step 3
PYTHONPATH=src .venv/bin/python -m eegbeat enhance    # step 4
PYTHONPATH=src .venv/bin/python -m eegbeat tempo      # step 5
PYTHONPATH=src .venv/bin/python -m eegbeat window     # step 6
PYTHONPATH=src .venv/bin/python -m eegbeat evaluate   # step 7

.venv/bin/python -m pytest
```

Every command takes optional song ids (21-30). Figures and tables go to `results/`. Run them in
order: `truth` makes the tapped tempos every later step scores against, and `evaluate` reads
the tables of `baseline` and `tempo`. A song file holds about 0.7 GB of doubles; the first use
of a song writes a float32 copy to `data/cache/` (0.35 GB each) that later steps read without
loading it all.

## Code layout

| Module | What |
|---|---|
| `data.py` | song table, download, `Song` (eeg as channels x time x people, 125 Hz) |
| `enhance.py` | beat and band covariances, PCA and GED spatial filters, comb filter |
| `tempo.py` | spectrum, local SNR, beat SNR, tempo scores over 50-200 BPM: peak, harmonic sum, autocorrelation, comb bank; tempo refinement |
| `evaluate.py` | tempo from taps, tempo accuracy (4 %, with octaves) |
| `cli.py` | one command per step |

## Data notes

- 20 people, 10 full songs (4:31-4:58) with electronic beats, 56-150 BPM. EEG from 128 electrodes
  (EGI), cleaned by the authors: 0.3 Hz highpass, 59-61 Hz notch, 50 Hz lowpass, downsampled to
  125 Hz, ICA for eye and heart artifacts, average reference. 125 channels left.
- Files `song21_Imputed.mat` to `song30_Imputed.mat` are songs 1-10 of the paper's table, in order.
  The tempos in `data.py` come from that table.
- Tapping (`TapIt.zip`) was a separate listen to a 35 s excerpt (1:00-1:34) of each song.
- The song audio is not published.

Losorelli S., Nguyen D. T., Dmochowski J. P., Kaneshiro B. NMED-T: A tempo-focused dataset of
cortical and behavioral responses to naturalistic music. ISMIR 2017, 339-346. Data under CC BY 3.0.
