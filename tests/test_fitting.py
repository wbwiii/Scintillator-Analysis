"""Tests of peak finding and fitting on made-up spectra."""

import pytest
from mock_data import PEAKS, make_spectrum
from scintillator.detection import PeakCandidate, find_spectrum_peaks
from scintillator.peaks import fit_gaussian_peak


@pytest.mark.parametrize("seed", range(5))
def test_finds_and_fits_the_known_peaks(seed):
    spectrum = make_spectrum(seed=seed)
    candidates = find_spectrum_peaks(spectrum)
    assert len(candidates) == 3

    cesium, cobalt_1, cobalt_2 = candidates
    fits = fit_gaussian_peak(spectrum, {"Cs-137": cesium})
    fits += fit_gaussian_peak(
        spectrum, {"Co-60 1173": cobalt_1, "Co-60 1332": cobalt_2}
    )
    for fit in fits:
        centroid, sigma, area = PEAKS[fit.name]
        # 5 error bars: a correct fit almost never misses by this much.
        assert abs(fit.centroid - centroid) < 5 * fit.centroid_error
        assert abs(fit.sigma - sigma) < 5 * fit.sigma_error
        assert abs(fit.area - area) < 5 * fit.area_error
        assert fit.reduced_chi2 < 1.5


@pytest.mark.parametrize("seed", range(5))
def test_noise_is_not_a_peak(seed):
    spectrum = make_spectrum(peaks={}, seed=seed)
    assert find_spectrum_peaks(spectrum) == []
    try:
        (fit,) = fit_gaussian_peak(spectrum, {"nothing": PeakCandidate(1000, 70)})
    except ValueError:
        return  # refusing to fit is also correct
    assert fit.significance < 5


def test_unknown_background_is_rejected():
    with pytest.raises(ValueError, match="unknown background"):
        fit_gaussian_peak(make_spectrum(), {"a": PeakCandidate(1000, 70)}, "cubic")
