# Scintillator-Analysis

Tools for analyzing count data from NaI(Tl) scintillation detectors, this data is in generated and taken from DAMM software in Applied Physics Lab. They find and fit the Cs-137 and Co-60 peaks, calibrate channels to energy, and measure
energy resolution at different voltages, shaping times and source positions.

This is a work in progress. Quality checks, plots and a command line are still
to come. 

## Setup

Needs Python 3.11 or newer. In PowerShell:

```powershell
git clone https://github.com/wbwiii/Scintillator-Analysis
cd Scintillator-Analysis
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

## Try it

```powershell
# Made-up data with known answers
.venv\Scripts\python tests\try_fitting.py

# Real data: list the possible peaks
.venv\Scripts\python tests\try_fitting.py 'path\to\D1$ 0.5us 920V 900V'

# Then fit them, giving the rough channels of Cs-137 and the two Co-60 peaks
.venv\Scripts\python tests\try_fitting.py 'path\to\D1$ 0.5us 920V 900V' --peaks 795 1323 1488
```

## Data files

Raw data is not included in this repository. Each file holds one
`channel, counts` pair per line. The settings are read from the file title:

`D2$ 0.5us 880V 860V` means detector 2, 0.5 µs shaping time, and 880 V on
detector 1 and 860 V on detector 2.

If the title does not contain them, as in the position runs, add `--detector`,
`--voltage` and `--shaping-time`.

## Resolution

- **Method I:** FWHM / centroid, both in channels.
- **Method II:** calibration slope × FWHM, in keV or as a percentage of the
  peak's known energy.

## Code

| File in `src/scintillator` | Purpose |
|---|---|
| `spectrum.py` | Load count files and their settings |
| `detection.py` | Find possible peaks |
| `peaks.py` | Fit peaks with Gaussians |
| `calibration.py` | Convert channels to keV |

## Tests

```powershell
.venv\Scripts\python -m pytest
```
