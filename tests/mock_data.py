"""Made-up spectra with known answers, for testing."""

import numpy as np
from scintillator.spectrum import RunSettings, Spectrum

SETTINGS = RunSettings(detector=1, voltage=900, shaping_time_us=0.5)

# Centroid, sigma and area of each made-up peak, in channels and counts. The
# centroids lie exactly on energy = SLOPE * channel + INTERCEPT.
SLOPE = 0.7
INTERCEPT = -90.0
PEAKS = {
    "Cs-137": ((661.657 - INTERCEPT) / SLOPE, 30.0, 100_000),
    "Co-60 1173": ((1173.228 - INTERCEPT) / SLOPE, 41.0, 100_000),
    "Co-60 1332": ((1332.492 - INTERCEPT) / SLOPE, 44.0, 90_000),
}


def make_spectrum(peaks=PEAKS, seed=0, settings=SETTINGS) -> Spectrum:
    """Make a spectrum with Gaussian peaks, a falling background and noise.

    The same seed always gives the same noise. Use ``peaks={}`` for a spectrum
    with no peaks.
    """
    channels = np.arange(4096)
    expected = 400 * np.exp(-channels / 1500)
    for centroid, sigma, area in peaks.values():
        height = area / (sigma * np.sqrt(2 * np.pi))
        expected += height * np.exp(-((channels - centroid) ** 2) / (2 * sigma**2))
    counts = np.random.default_rng(seed).poisson(expected)
    return Spectrum(channels, counts, settings)
