"""Peak fitting and peak results."""

import math
from dataclasses import dataclass
import numpy as np
from lmfit.models import GaussianModel, PolynomialModel
from scintillator.detection import FWHM_PER_SIGMA, PeakCandidate
from scintillator.spectrum import RunSettings, Spectrum

# Highest power of the channel number in each background shape.
_BACKGROUND_DEGREES = {"constant": 0, "linear": 1, "quadratic": 2}


@dataclass(frozen=True)
class PeakFit:
    """Result of fitting one peak with a Gaussian on a smooth background.

    Positions and widths are in channels. Errors are one standard deviation.
    The background at channel x is
    ``background_curve * x**2 + background_slope * x + background_intercept``.

    A PeakFit is not proof of a peak. Where there is nothing to fit, the area
    comes out close to zero, or even negative, so check ``significance``.

    Attributes:
        name: Name of the peak, such as "Cs-137".
        settings: Settings of the run the peak was measured in.
        centroid: Center of the peak.
        sigma: Standard deviation of the Gaussian.
        area: Counts in the peak, without the background.
        centroid_error: Uncertainty of the centroid.
        sigma_error: Uncertainty of sigma.
        area_error: Uncertainty of the area.
        reduced_chi2: Goodness of the fit. About 1 is good; well above 1 means
            the model does not follow the counts. Peaks fitted together share
            one value.
        background_slope: Straight-line part of the background.
        background_intercept: Constant part of the background.
        background_curve: Curved part of the background; 0 for a straight line.
    """

    name: str
    settings: RunSettings
    centroid: float
    sigma: float
    area: float
    centroid_error: float
    sigma_error: float
    area_error: float
    reduced_chi2: float
    background_slope: float
    background_intercept: float
    background_curve: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name cannot be empty")
        if not math.isfinite(self.area):
            raise ValueError(f"area must be a number, got {self.area}")
        for name in ("centroid", "sigma"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number, got {value}")
        for name in ("centroid_error", "sigma_error", "area_error", "reduced_chi2"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be zero or a positive number, got {value}")

    @property
    def fwhm(self) -> float:
        """Full width at half maximum, in channels."""
        return FWHM_PER_SIGMA * self.sigma

    @property
    def fwhm_error(self) -> float:
        """Uncertainty of the FWHM, in channels."""
        return FWHM_PER_SIGMA * self.sigma_error

    @property
    def resolution(self) -> float:
        """Method I resolution: FWHM / centroid in channels, as a fraction.

        0.07 means 7%. Method II converts the FWHM to keV, so it needs an
        energy calibration and is not calculated here.
        """
        return self.fwhm / self.centroid

    @property
    def resolution_error(self) -> float:
        """Uncertainty of the Method I resolution, as a fraction.

        Treats the centroid and sigma errors as independent.
        """
        return self.resolution * math.hypot(
            self.sigma_error / self.sigma, self.centroid_error / self.centroid
        )

    @property
    def height(self) -> float:
        """Counts per channel at the top of the peak, without the background."""
        return self.area / (self.sigma * math.sqrt(2 * math.pi))

    @property
    def significance(self) -> float:
        """How many times larger the area is than its uncertainty."""
        return self.area / self.area_error

    @property
    def background_counts(self) -> float:
        """Background counts under the peak, within 3 sigma of the centroid."""
        reach = 3 * self.sigma
        level = (
            self.background_curve * self.centroid**2
            + self.background_slope * self.centroid
            + self.background_intercept
        )
        return 2 * reach * level + self.background_curve * 2 * reach**3 / 3


def fit_gaussian_peak(spectrum: Spectrum,candidates: dict[str, PeakCandidate],background: str | None = None,
) -> list[PeakFit]:
    """Fit one peak, or several neighboring peaks, with Gaussians.

    Give peaks together when the tail of one reaches into another, such as the
    two Co-60 peaks. Fitting each alone would count the other peak's tail as
    part of its own width and area. Peaks fitted together share one background.

    Uses the channels within 3 sigma of each candidate and everything between
    them. Each channel is weighted by its counting uncertainty, the square
    root of its counts.

    Args:
        spectrum: Spectrum that contains the peaks.
        candidates: Where to start looking for each peak, by peak name, such
            as ``{"Cs-137": PeakCandidate(channel=950, fwhm=65)}``.
        background: "constant", "linear" or "quadratic". By default, linear
            for one peak and quadratic for several, because a straight line
            does not follow the counts over a window that wide.

    Returns:
        One PeakFit per candidate, in the order given.

    Raises:
        ValueError: If the input is unusable, the fit fails, or a centroid or
            width runs to the edge of its allowed range.
    """
    if not candidates:
        raise ValueError("give at least one candidate to fit")
    if background is None:
        background = "linear" if len(candidates) == 1 else "quadratic"
    if background not in _BACKGROUND_DEGREES:
        raise ValueError(
            f"unknown background {background!r}; "
            f"use one of {', '.join(_BACKGROUND_DEGREES)}"
        )
    label = " and ".join(candidates)

    # Each peak gets a window of 3 sigma either side; the fit covers them all.
    sigmas = [peak.fwhm / FWHM_PER_SIGMA for peak in candidates.values()]
    windows = [
        (peak.channel - 3 * sigma, peak.channel + 3 * sigma)
        for peak, sigma in zip(candidates.values(), sigmas)
    ]
    low = min(window[0] for window in windows)
    high = max(window[1] for window in windows)
    data = spectrum.window(low, high)

    # Channels are measured from the middle of the window, not channel 0, which keeps the background's parameters from being strongly linked.
    middle = (low + high) / 2
    x = data.channels - middle
    y = data.counts.astype(float)

    model = PolynomialModel(_BACKGROUND_DEGREES[background], prefix="background_")
    for i in range(len(candidates)):
        model += GaussianModel(prefix=f"peak{i}_")
    parameters = model.make_params()

    level = min(y[0], y[-1])
    for name in parameters:
        if name.startswith("background_"):
            parameters[name].set(value=0)
    parameters["background_c0"].set(value=level)
    for i, (sigma, window) in enumerate(zip(sigmas, windows)):
        start, end = window[0] - middle, window[1] - middle
        height = max(y[(x >= start) & (x <= end)].max(initial=0.0) - level, 1.0)
        parameters[f"peak{i}_center"].set(value=(start + end) / 2, min=start, max=end)
        parameters[f"peak{i}_sigma"].set(value=sigma, min=sigma / 6, max=sigma * 6)
        parameters[f"peak{i}_amplitude"].set(value=height * sigma * math.sqrt(2 * math.pi))

    free = sum(parameter.vary for parameter in parameters.values())
    if x.size <= free:
        raise ValueError(
            f"{label}: only {x.size} channels in the window; "
            f"need more than {free} to fit"
        )

    result = model.fit(
        y,
        parameters,
        x=x,
        weights=1 / np.sqrt(np.maximum(y, 1.0)),  # empty channels count as 1
        scale_covar=False,  # keep the uncertainties set by the counts
    )
    if not result.success:
        raise ValueError(f"{label}: the fit failed: {result.message}")

    for i, name in enumerate(candidates):
        for quantity, text in (("center", "centroid"), ("sigma", "width")):
            fitted = result.params[f"peak{i}_{quantity}"]
            margin = 0.001 * (fitted.max - fitted.min)
            if not fitted.min + margin < fitted.value < fitted.max - margin:
                raise ValueError(
                    f"{name}: the fitted {text} ran to the edge of its allowed "
                    "range, so there may be no clear peak here"
                )
    if not result.errorbars:
        raise ValueError(f"{label}: could not estimate the uncertainties")

    # Rewriting the background so it is measured from channel 0.
    level, slope, curve = (
        result.params[name].value if name in result.params else 0.0
        for name in ("background_c0", "background_c1", "background_c2")
    )
    intercept = level - slope * middle + curve * middle**2
    slope = slope - 2 * curve * middle

    fits = []
    for i, name in enumerate(candidates):
        centroid = result.params[f"peak{i}_center"]
        sigma = result.params[f"peak{i}_sigma"]
        area = result.params[f"peak{i}_amplitude"]
        fits.append(
            PeakFit(
                name=name,
                settings=spectrum.settings,
                centroid=float(centroid.value + middle),
                sigma=float(sigma.value),
                area=float(area.value),
                centroid_error=float(centroid.stderr),
                sigma_error=float(sigma.stderr),
                area_error=float(area.stderr),
                reduced_chi2=float(result.redchi),
                background_slope=float(slope),
                background_intercept=float(intercept),
                background_curve=float(curve),
            )
        )
    return fits
