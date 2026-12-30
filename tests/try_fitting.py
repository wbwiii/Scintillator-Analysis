"""Try the peak finding, fitting and calibration on one spectrum.

Made-up data:
    python tests/try_fitting.py

Real data. First list the peaks the software finds:
    python tests/try_fitting.py 'path/to/D1$ 0.5us 920V 900V'

Then say roughly where the peaks are, in channels: Cs-137 alone, or Cs-137 and
both Co-60 peaks. The Co-60 sum peak may be added at the end:
    python tests/try_fitting.py 'path/to/file' --peaks 795 1323 1488
"""

import argparse
from mock_data import PEAKS, make_spectrum
from scintillator.calibration import PEAK_ENERGIES, fit_calibration
from scintillator.detection import find_spectrum_peaks
from scintillator.peaks import fit_gaussian_peak
from scintillator.spectrum import Spectrum


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", nargs="?", help="raw count file; omit for made-up data")
    parser.add_argument("--peaks", nargs="+", type=float, metavar="CHANNEL")
    parser.add_argument("--seed", type=int, default=0, help="noise of the made-up data")
    parser.add_argument("--detector", type=int, help="if not in the file title")
    parser.add_argument("--voltage", type=float, help="if not in the file title")
    parser.add_argument("--shaping-time", type=float, help="if not in the file title")
    args = parser.parse_args()
    if args.peaks and len(args.peaks) not in (1, 3, 4):
        parser.error("--peaks takes 1, 3 or 4 channels")
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


def run(args: argparse.Namespace) -> None:
    if args.file:
        settings = {
            "detector": args.detector,
            "voltage": args.voltage,
            "shaping_time_us": args.shaping_time,
        }
        given = {name: value for name, value in settings.items() if value is not None}
        spectrum = Spectrum.from_file(args.file, **given)
        channels = args.peaks
    else:
        spectrum = make_spectrum(seed=args.seed)
        channels = args.peaks or [centroid for centroid, _, _ in PEAKS.values()]
    print(spectrum.settings)

    found = find_spectrum_peaks(spectrum)
    print("\nPossible peaks:")
    for peak in found:
        print(f"  channel {peak.channel:6.0f}   FWHM {peak.fwhm:5.0f}")
    if not channels:
        print("\nTo fit them, run again with --peaks and their channels.")
        return

    # Use the possible peak nearest to each channel given.
    candidates = {}
    for name, channel in zip(PEAK_ENERGIES, channels):
        nearest = min(found, key=lambda peak: abs(peak.channel - channel), default=None)
        if nearest is None or abs(nearest.channel - channel) > nearest.fwhm:
            raise ValueError(f"no possible peak near channel {channel:.0f} for {name}")
        candidates[name] = nearest

    fits = []
    for group in (["Cs-137"], ["Co-60 1173", "Co-60 1332"], ["Co-60 sum"]):
        chosen = {name: candidates[name] for name in group if name in candidates}
        if chosen:
            fits += fit_gaussian_peak(spectrum, chosen)

    print("\nFits, in channels:")
    for fit in fits:
        print(
            f"  {fit.name:10}  centroid {fit.centroid:7.1f} +/- {fit.centroid_error:.1f}"
            f"   FWHM {fit.fwhm:6.1f} +/- {fit.fwhm_error:.1f}"
            f"   area {fit.area:7.0f} +/- {fit.area_error:.0f}"
            f"   chi2 {fit.reduced_chi2:.2f}"
        )
        if not args.file:
            centroid, sigma, area = PEAKS[fit.name]
            print(
                f"  {'true value':10}  centroid {centroid:7.1f}"
                f"         FWHM {2.35482 * sigma:6.1f}         area {area:7.0f}"
            )

    if len(fits) < 3:
        print("\nMethod I resolution:")
        for fit in fits:
            print(f"  {fit.name:10}  {fit.resolution:.2%} +/- {fit.resolution_error:.2%}")
        print("Method II needs Cs-137 and both Co-60 peaks for a calibration.")
        return

    calibration = fit_calibration(fits[:3])  # the sum peak is left out
    print(
        f"\nCalibration: slope {calibration.slope:.4f} +/- {calibration.slope_error:.4f}"
        f" keV/channel, intercept {calibration.intercept:.1f}"
        f" +/- {calibration.intercept_error:.1f} keV"
    )
    print("\nResolution:")
    for fit in fits:
        known = PEAK_ENERGIES[fit.name]
        print(
            f"  {fit.name:10}  Method I {fit.resolution:.2%} +/- {fit.resolution_error:.2%}"
            f"   Method II {calibration.resolution(fit, known):.2%}"
            f" +/- {calibration.resolution_error(fit, known):.2%}"
            f" ({calibration.fwhm_kev(fit):.1f} keV)"
            f"   energy off by {calibration.to_energy(fit.centroid) - known:+.1f} keV"
        )


if __name__ == "__main__":
    main()
