"""Tests of the energy calibration."""

from dataclasses import replace
import pytest
from mock_data import INTERCEPT, PEAKS, SETTINGS, SLOPE
from scintillator.calibration import PEAK_ENERGIES, fit_calibration
from scintillator.peaks import PeakFit


def make_fits(shifts=(0, 0, 0)):
    return [
        PeakFit(name, SETTINGS, centroid + shift, sigma, area, 0.1, 0.1, 400, 1, 0, 100)
        for (name, (centroid, sigma, area)), shift in zip(PEAKS.items(), shifts)
    ]


def test_recovers_the_known_line():
    calibration = fit_calibration(make_fits())
    assert calibration.slope == pytest.approx(SLOPE)
    assert calibration.intercept == pytest.approx(INTERCEPT)
    assert calibration.to_energy(PEAKS["Cs-137"][0]) == pytest.approx(661.657)


def test_peaks_off_the_line_give_larger_errors():
    small = fit_calibration(make_fits((0, 0.5, 0)))
    large = fit_calibration(make_fits((0, 5, 0)))
    assert 0 < small.slope_error < large.slope_error


def test_errors_are_not_zero_when_the_peaks_line_up():
    calibration = fit_calibration(make_fits())
    # Centroid errors of 0.1 channel over a range of about 960 channels.
    assert 0.5e-4 < calibration.slope_error < 2e-4


def test_method_2_resolution():
    fits = make_fits()
    calibration = fit_calibration(fits)
    cesium = fits[0]
    fwhm = 2.35482 * 30 * SLOPE
    assert calibration.fwhm_kev(cesium) == pytest.approx(fwhm)
    resolution = calibration.resolution(cesium, PEAK_ENERGIES["Cs-137"])
    assert resolution == pytest.approx(fwhm / 661.657)
    assert resolution > cesium.resolution  # Method II is larger here
    # The slope is known far better than sigma, so sigma's error dominates.
    assert calibration.fwhm_kev_error(cesium) == pytest.approx(fwhm * 0.1 / 30, rel=1e-2)


def test_unusable_peaks_are_rejected():
    fits = make_fits()
    with pytest.raises(ValueError, match="at least three"):
        fit_calibration(fits[:2])
    with pytest.raises(ValueError, match="only be used once"):
        fit_calibration([fits[0], *fits[:2]])
    with pytest.raises(ValueError, match="no known energy for mystery"):
        fit_calibration([*fits, replace(fits[0], name="mystery")])

    other = replace(fits[0], settings=replace(SETTINGS, voltage=880))
    with pytest.raises(ValueError, match="same settings"):
        fit_calibration([other, *fits[1:]])
    with pytest.raises(ValueError, match="voltage"):
        fit_calibration(fits).fwhm_kev(other)
