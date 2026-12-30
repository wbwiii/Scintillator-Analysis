"""Energy calibration: converting channels to keV."""

import math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import curve_fit
from scintillator.peaks import PeakFit
from scintillator.spectrum import RunSettings

# Known peak energies, in keV. 
PEAK_ENERGIES = {
    "Cs-137": 661.657,
    "Co-60 1173": 1173.228,
    "Co-60 1332": 1332.492,
    "Co-60 sum": 2505.720,
}


@dataclass(frozen=True)
class Calibration:
    """Straight line that converts channels to energy.

    ``energy = slope * channel + intercept``

    A calibration only holds for the detector, voltage and shaping time it was
    made with. Errors are one standard deviation.

    Attributes:
        settings: Settings of the run the calibration was made from.
        slope: Energy per channel, in keV.
        intercept: Energy at channel 0, in keV. Usually negative.
        slope_error: Uncertainty of the slope.
        intercept_error: Uncertainty of the intercept.
    """

    settings: RunSettings
    slope: float
    intercept: float
    slope_error: float
    intercept_error: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.slope) and self.slope > 0):
            raise ValueError(f"slope must be a positive number, got {self.slope}")
        if not math.isfinite(self.intercept):
            raise ValueError(f"intercept must be a number, got {self.intercept}")
        for name in ("slope_error", "intercept_error"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be zero or a positive number, got {value}")

    def to_energy(self, channel: float | np.ndarray) -> float | np.ndarray:
        """Convert a channel, or an array of channels, to keV.

        Less reliable far outside the range of the peaks used to calibrate.
        """
        return self.slope * channel + self.intercept

    def fwhm_kev(self, peak: PeakFit) -> float:
        """Method II resolution of a peak in keV: slope * FWHM."""
        self._check_settings(peak)
        return self.slope * peak.fwhm

    def fwhm_kev_error(self, peak: PeakFit) -> float:
        """Uncertainty of the Method II resolution, in keV."""
        return self.fwhm_kev(peak) * math.hypot(
            self.slope_error / self.slope, peak.sigma_error / peak.sigma
        )

    def resolution(self, peak: PeakFit, energy: float) -> float:
        """Method II resolution as a fraction of the peak's known energy.

        0.07 means 7%. Method I, ``PeakFit.resolution``, divides channels by
        channels instead. The two differ because channel 0 is not 0 keV.
        """
        if energy <= 0:
            raise ValueError(f"energy must be positive, got {energy}")
        return self.fwhm_kev(peak) / energy

    def resolution_error(self, peak: PeakFit, energy: float) -> float:
        """Uncertainty of the Method II resolution, as a fraction."""
        return self.resolution(peak, energy) * (
            self.fwhm_kev_error(peak) / self.fwhm_kev(peak)
        )

    def _check_settings(self, peak: PeakFit) -> None:
        """Refuse a peak measured with settings that change the energy scale."""
        for name in ("detector", "voltage", "shaping_time_us"):
            own, other = getattr(self.settings, name), getattr(peak.settings, name)
            if own != other:
                raise ValueError(
                    f"{peak.name}: the calibration was made with {name} {own}, "
                    f"but the peak was measured with {other}"
                )


def fit_calibration(
    peaks: list[PeakFit], energies: dict[str, float] | None = None
) -> Calibration:
    """Fit a calibration to peaks of known energy from one spectrum.

    Leave the Co-60 sum peak out. It is only visible in some runs, and the
    detector is not perfectly linear up to 2505.7 keV, so using it changes the
    slope by about 2% and makes runs with and without it hard to compare.

    Every peak counts equally. The peaks miss a perfect straight line by more
    than their centroid errors, so those errors would be misleading weights.
    The uncertainties come from the size of the misses instead, but are never
    smaller than the centroid errors allow. With only three peaks they are
    rough.

    Args:
        peaks: At least three fitted peaks, all with the same settings.
        energies: Energy of each peak in keV, by peak name. Uses
            ``PEAK_ENERGIES`` if not given.

    Raises:
        ValueError: If there are too few peaks, a name is repeated or has no
            known energy, or the peaks come from different settings.
    """
    if energies is None:
        energies = PEAK_ENERGIES
    names = [peak.name for peak in peaks]
    if len(peaks) < 3:
        raise ValueError(f"need at least three peaks to calibrate, got {len(peaks)}")
    if len(set(names)) < len(names):
        raise ValueError(f"each peak can only be used once, got {', '.join(names)}")
    unknown = [name for name in names if name not in energies]
    if unknown:
        raise ValueError(f"no known energy for {', '.join(unknown)}")
    if any(peak.settings != peaks[0].settings for peak in peaks):
        raise ValueError("the peaks were not all measured with the same settings")

    channel = np.array([peak.centroid for peak in peaks])
    energy = np.array([energies[name] for name in names])
    start = np.polyfit(channel, energy, 1)

    # One typical centroid error, in keV, for all peaks, so they count equally.
    errors = np.array([peak.centroid_error for peak in peaks])
    typical_error = start[0] * math.sqrt(np.mean(errors**2))
    (slope, intercept), covariance = curve_fit(
        lambda x, slope, intercept: slope * x + intercept,
        channel,
        energy,
        p0=start,
        sigma=np.full(channel.size, typical_error),
        absolute_sigma=True,
    )

    # Widen the uncertainties if the peaks miss the line by more than that.
    misses = energy - (slope * channel + intercept)
    reduced_chi2 = np.sum((misses / typical_error) ** 2) / (channel.size - 2)
    slope_error, intercept_error = np.sqrt(
        np.diag(covariance) * max(reduced_chi2, 1.0)
    )
    return Calibration(
        settings=peaks[0].settings,
        slope=float(slope),
        intercept=float(intercept),
        slope_error=float(slope_error),
        intercept_error=float(intercept_error),
    )
