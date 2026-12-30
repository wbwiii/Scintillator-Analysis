"""Detector run settings and count spectra."""

import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np

# Matches titles ex: "D1$ 0.25us 1000V 980V" or "D2$ 0p5us 880V 860V.txt".
_TITLE_PATTERN = re.compile(
    r"D(?P<detector>\d+)\$\s+"
    r"(?P<shaping>\d+(?:[.p]\d+)?)\s*(?:us?)?\s+"
    r"(?P<voltages>\d{3,4}V?(?:\s+\d{3,4}V?)*)"
    r"(?:\.(?:txt|csv))?"
)


@dataclass(frozen=True)
class RunSettings:
    """Settings used to record one spectrum.

    There are two kinds of run:

    * Standard runs vary the voltage and shaping time. Their settings can be
      read from the file title with ``from_title``.
    * Positional isolation runs use a different setup: two large lead blocks,
      separated by a slit of about 1/16 inch, isolate one part of the detector
      so the Cs-137 response can be measured at that position along the
      crystal. Their titles do not contain the settings, so enter them by hand
      and set ``position_inches``.

    Attributes:
        detector: Detector number, starting at 1.
        voltage: High voltage applied to this detector, in volts.
        shaping_time_us: Amplifier shaping time, in microseconds.
        position_inches: Source position in inches from the end of the crystal,
            for a positional isolation run, or None for a standard run.
        duration_s: How long the run lasted, in seconds, or None if unknown.
    """

    detector: int
    voltage: float
    shaping_time_us: float
    position_inches: float | None = None
    duration_s: float | None = None

    def __post_init__(self) -> None:
        if self.detector < 1:
            raise ValueError(f"detector must be 1 or higher, got {self.detector}")
        if self.voltage <= 0:
            raise ValueError(f"voltage must be positive, got {self.voltage}")
        if self.shaping_time_us <= 0:
            raise ValueError(
                f"shaping_time_us must be positive, got {self.shaping_time_us}"
            )
        if self.position_inches is not None and self.position_inches < 0:
            raise ValueError(
                f"position_inches cannot be negative, got {self.position_inches}"
            )
        if self.duration_s is not None and self.duration_s <= 0:
            raise ValueError(f"duration_s must be positive, got {self.duration_s}")

    @classmethod
    def from_title(cls, title: str, **overrides) -> "RunSettings":
        """Read the settings from a file title.

        Titles look like ``D2$ 0.5us 880V 860V``: the detector, the shaping
        time, then one voltage per detector in order. Detector 2 therefore
        gets 860 V here.

        Args:
            title: File title, with or without a .txt or .csv ending.
            **overrides: Any RunSettings field. These win over the title.

        Raises:
            ValueError: If a required setting is in neither the title nor the
                overrides.
        """
        values = {}
        match = _TITLE_PATTERN.fullmatch(title.strip())
        if match:
            values["detector"] = int(match["detector"])
            values["shaping_time_us"] = float(match["shaping"].replace("p", "."))
        values.update(overrides)

        # The voltage depends on the detector, which may have been overridden.
        if match and "voltage" not in values:
            voltages = [float(v) for v in re.findall(r"\d+", match["voltages"])]
            if 1 <= values["detector"] <= len(voltages):
                values["voltage"] = voltages[values["detector"] - 1]

        required = ("detector", "voltage", "shaping_time_us")
        missing = [name for name in required if name not in values]
        if missing:
            raise ValueError(
                f"could not read {', '.join(missing)} from title {title!r}; "
                "enter the missing settings by hand"
            )
        return cls(**values)


@dataclass(frozen=True, eq=False)
class Spectrum:
    """Counts recorded in each channel by one detector during one run.

    Attributes:
        channels: Channel numbers.
        counts: Number of counts in each channel.
        settings: Settings the spectrum was recorded with.
    """

    channels: np.ndarray
    counts: np.ndarray
    settings: RunSettings

    def __post_init__(self) -> None:
        # Keeping the read only copies so the recorded data cannot change by accident.
        for name in ("channels", "counts"):
            values = np.array(getattr(self, name))
            values.setflags(write=False)
            object.__setattr__(self, name, values)

        if self.channels.ndim != 1 or self.channels.shape != self.counts.shape:
            raise ValueError("channels and counts must be 1-D and the same length")
        if self.channels.size == 0:
            raise ValueError("a spectrum needs at least one channel")
        if np.any(self.counts < 0):
            raise ValueError("counts cannot be negative")

    @classmethod
    def from_file(cls, path: str | Path, **overrides) -> "Spectrum":
        """Load a spectrum from a raw count file.

        Each line holds ``channel, counts``. The first line may instead be a
        header, such as ``4096 4096 0`` or ``Channel,Counts``.

        Args:
            path: File to load. Its name is used as the title for the settings.
            **overrides: Any RunSettings field. These win over the title.

        Raises:
            ValueError: If the file is a HISMAN error message, is empty or has
                an unreadable line, or if required settings are missing.
        """
        path = Path(path)
        text = path.read_text()
        if "HISMAN error" in text:
            raise ValueError(f"{path.name!r} contains a HISMAN error message instead of counts; the original export failed"
            )

        channels = []
        counts = []
        lines = [
            (number, line)
            for number, line in enumerate(text.splitlines(), start=1)
            if line.strip()
        ]
        for index, (number, line) in enumerate(lines):
            try:
                channel, count = (int(value) for value in line.split(","))
            except ValueError:
                if index == 0:
                    continue  # header line
                raise ValueError(
                    f"{path.name!r} line {number} is not 'channel, counts': {line!r}"
                ) from None
            channels.append(channel)
            counts.append(count)
        if not channels:
            raise ValueError(f"{path.name!r} contains no counts")

        return cls(channels, counts, RunSettings.from_title(path.name, **overrides))

    def window(self, low: float, high: float) -> "Spectrum":
        """Return the part of the spectrum from channel low to high, inclusive."""
        if low > high:
            raise ValueError(f"low ({low}) must not be greater than high ({high})")
        inside = (self.channels >= low) & (self.channels <= high)
        if not inside.any():
            raise ValueError(f"no channels between {low} and {high}")
        return Spectrum(self.channels[inside], self.counts[inside], self.settings)
