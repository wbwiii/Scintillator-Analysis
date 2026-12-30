"""Finding possible peaks in a spectrum."""

import math
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths
from scintillator.spectrum import Spectrum

# FWHM = 2 * sqrt(2 * ln 2) * sigma for a Gaussian, about 2.355 * sigma.
FWHM_PER_SIGMA = 2 * math.sqrt(2 * math.log(2))


@dataclass(frozen=True)
class PeakCandidate:
    """A place in a spectrum where there may be a peak.

    A candidate is only a starting point for a fit, not a measurement. Every
    detection method gives its results in this form. A peak picked by hand
    needs only a channel and a width: ``PeakCandidate(channel=950, fwhm=65)``.

    Attributes:
        channel: Approximate center of the peak.
        fwhm: Approximate full width at half maximum, in channels.
        height: Counts at the top of the peak, including the background, or
            None if not measured.
        prominence: How far the peak stands above its surroundings, in counts,
            or None if not measured.
        left: Channel where the peak begins, or None if not measured.
        right: Channel where the peak ends, or None if not measured.
        method: How the peak was found, such as "scipy" or "manual".
    """

    channel: float
    fwhm: float
    height: float | None = None
    prominence: float | None = None
    left: float | None = None
    right: float | None = None
    method: str = "manual"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.channel) and self.channel >= 0):
            raise ValueError(
                f"channel must be zero or a positive number, got {self.channel}"
            )
        if not (math.isfinite(self.fwhm) and self.fwhm > 0):
            raise ValueError(f"fwhm must be a positive number, got {self.fwhm}")
        for name in ("height", "prominence"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number, got {value}")
        if self.left is not None and not self.left <= self.channel:
            raise ValueError(
                f"left ({self.left}) must not be above channel ({self.channel})"
            )
        if self.right is not None and not self.right >= self.channel:
            raise ValueError(
                f"right ({self.right}) must not be below channel ({self.channel})"
            )
        if not self.method.strip():
            raise ValueError("method cannot be empty")


def find_spectrum_peaks(
    spectrum: Spectrum,
    *,
    low: float | None = None,
    high: float | None = None,
    min_significance: float = 20,
    min_height: float = 0,
    min_prominence: float = 0,
    min_distance: float = 1,
    min_fwhm: float = 20,
    max_fwhm: float = 200,
    smoothing: float = 10,
    method: str = "scipy",
) -> list[PeakCandidate]:
    """Find places in a spectrum where there may be a peak.

    Works on a smoothed copy of the counts, so that random bumps are not taken
    for peaks. The spectrum itself is not changed, and fits still use the
    original counts. Some candidates may be other features, such as Compton
    edges, so check them before relying on them.

    Args:
        spectrum: Spectrum to search.
        low: Ignore peaks below this channel.
        high: Ignore peaks above this channel.
        min_significance: How many times larger than the counting noise the
            prominence must be. Unlike a limit in counts, this suits both long
            and short runs.
        min_height: Smallest height, in counts.
        min_prominence: Smallest prominence, in counts.
        min_distance: Smallest spacing between peaks, in channels. The lower
            of two closer peaks is dropped.
        min_fwhm: Smallest width, in channels.
        max_fwhm: Largest width, in channels.
        smoothing: Sigma of the Gaussian smoothing, in channels; 0 for none.
        method: Detection method. Only "scipy" is available so far.

    Returns:
        The candidates in channel order; empty if there are none. Heights and
        prominences come from the smoothed counts. Widths are corrected for
        the smoothing. ``left`` and ``right`` are where the peak has fallen by
        90% of its prominence.

    Raises:
        ValueError: If the method is unknown or a limit is unusable.
    """
    if method != "scipy":
        raise ValueError(f"unknown detection method {method!r}; use 'scipy'")
    if smoothing < 0:
        raise ValueError(f"smoothing cannot be negative, got {smoothing}")
    if min_distance < 1:
        raise ValueError(f"min_distance must be 1 or more, got {min_distance}")
    if not 0 < min_fwhm <= max_fwhm:
        raise ValueError(
            "min_fwhm must be positive and not above max_fwhm, "
            f"got {min_fwhm} and {max_fwhm}"
        )
    low = -math.inf if low is None else low
    high = math.inf if high is None else high
    if low > high:
        raise ValueError(f"low ({low}) must not be greater than high ({high})")

    counts = spectrum.counts.astype(float)
    noise = np.sqrt(np.maximum(counts, 1.0))  # empty channels count as 1
    if smoothing > 0:
        counts = gaussian_filter1d(counts, smoothing)
        # Smoothing averages the noise of neighboring channels. Smoothing a
        # single spike shows the weight each channel gets in that average.
        spike = np.zeros(2 * math.ceil(4 * smoothing) + 3)
        spike[spike.size // 2] = 1.0
        weights = gaussian_filter1d(spike, smoothing)
        noise = np.sqrt(np.maximum(counts, 1.0) * np.sum(weights**2))

    # Search the whole spectrum and apply low and high afterwards, so that a
    # peak near a limit is still measured against its real surroundings.
    tops, properties = find_peaks(
        counts, height=min_height, prominence=min_prominence, distance=min_distance
    )
    prominences = properties["prominences"]
    widths = peak_widths(counts, tops, rel_height=0.5)[0]
    _, _, lefts, rights = peak_widths(counts, tops, rel_height=0.9)
    positions = np.arange(counts.size)

    candidates = []
    for top, prominence, width, left, right in zip(
        tops, prominences, widths, lefts, rights
    ):
        channel = float(spectrum.channels[top])
        # Smoothing widens a Gaussian peak; the widths add in quadrature.
        fwhm = math.sqrt(max(width**2 - (FWHM_PER_SIGMA * smoothing) ** 2, 0.0))
        if (
            low <= channel <= high
            and min_fwhm <= fwhm <= max_fwhm
            and prominence >= min_significance * noise[top]
        ):
            candidates.append(
                PeakCandidate(
                    channel=channel,
                    fwhm=fwhm,
                    height=float(counts[top]),
                    prominence=float(prominence),
                    left=float(np.interp(left, positions, spectrum.channels)),
                    right=float(np.interp(right, positions, spectrum.channels)),
                    method=method,
                )
            )
    return candidates
