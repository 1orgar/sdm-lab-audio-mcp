"""Low-sidelobe windowing (Blackman-Harris 7-term, Kaiser) and sub-bin peak interpolation.

Designed for asynchronous DAC -> ADC clock domains where test tones are non-coherent
with the FFT bin grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Exact 7-term Blackman-Harris (Heinzel / Nuttall-style) coefficients:
# Highest sidelobe < -180 dB, main-lobe half-width ~ 7 bins.
BH7_COEFFS: tuple[float, ...] = (
    0.27105140069342,
    -0.43329793923448,
    0.21812299954311,
    -0.06592544638803,
    0.01081174209837,
    -0.00077658482522,
    0.00001388721735,
)

# Default main-lobe half-width (in FFT bins) that captures >99.999999% of lobe power.
WINDOW_MAIN_LOBE_HALF_WIDTH: dict[str, int] = {
    "bh7": 7,
    "blackman_harris_7": 7,
    "kaiser": 8,
    "hann": 3,
    "rect": 1,
}


@dataclass(frozen=True)
class WindowStats:
    """Calibration gains of an analysis window."""

    name: str
    length: int
    coherent_gain: float
    noise_power_gain: float
    enbw_bins: float
    main_lobe_half_width: int


@dataclass(frozen=True)
class SpectrumResult:
    """Calibrated one-sided rFFT spectrum for a single channel."""

    freqs: np.ndarray
    mag_linear: np.ndarray  # Sine-peak calibrated amplitude (1.0 == 0 dBFS sine)
    power_rms: np.ndarray  # Parseval-calibrated mean-square power per bin (sum == rms^2)
    mag_db: np.ndarray  # 20*log10(mag_linear)
    sample_rate: float
    n_fft: int
    df_hz: float
    window: WindowStats


def blackman_harris_7term(n: int) -> np.ndarray:
    """Generate a periodic 7-term Blackman-Harris window of length n."""
    if n <= 0:
        raise ValueError(f"Window length must be positive, got {n}")
    idx = np.arange(n, dtype=np.float64)
    phase = 2.0 * np.pi * idx / float(n)
    w = np.full(n, BH7_COEFFS[0], dtype=np.float64)
    for k in range(1, len(BH7_COEFFS)):
        w += BH7_COEFFS[k] * np.cos(k * phase)
    return w


def kaiser_window(n: int, beta: float = 18.0) -> np.ndarray:
    """Generate a Kaiser window (default beta=18 -> ~-155 dB sidelobes)."""
    if n <= 0:
        raise ValueError(f"Window length must be positive, got {n}")
    return np.kaiser(n, beta).astype(np.float64)


def make_window(name: str, n: int, kaiser_beta: float = 18.0) -> tuple[np.ndarray, WindowStats]:
    """Create a named window and compute its calibration statistics."""
    key = name.lower().strip()
    if key in ("bh7", "blackman_harris_7", "blackman-harris-7"):
        w = blackman_harris_7term(n)
        canon = "bh7"
    elif key == "kaiser":
        w = kaiser_window(n, beta=kaiser_beta)
        canon = "kaiser"
    elif key == "hann":
        idx = np.arange(n, dtype=np.float64)
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * idx / float(n))
        canon = "hann"
    elif key in ("rect", "rectangular", "boxcar"):
        w = np.ones(n, dtype=np.float64)
        canon = "rect"
    else:
        raise ValueError(f"Unsupported window '{name}'. Use 'bh7', 'kaiser', 'hann', or 'rect'.")

    cg = float(np.mean(w))
    npg = float(np.mean(w * w))
    enbw = npig = npg / (cg * cg)
    _ = npig
    stats = WindowStats(
        name=canon,
        length=n,
        coherent_gain=cg,
        noise_power_gain=npg,
        enbw_bins=enbw,
        main_lobe_half_width=WINDOW_MAIN_LOBE_HALF_WIDTH[canon],
    )
    return w, stats


def compute_rfft_spectrum(
    x: np.ndarray,
    sample_rate: float,
    window: str = "bh7",
    remove_dc: bool = True,
    kaiser_beta: float = 18.0,
) -> SpectrumResult:
    """Compute a Parseval- and amplitude-calibrated one-sided rFFT spectrum."""
    sig = np.asarray(x, dtype=np.float64)
    if sig.ndim != 1:
        raise ValueError(f"Expected 1D signal for spectrum computation, got shape {sig.shape}")
    n = sig.shape[0]
    if n < 16:
        raise ValueError(f"Signal too short for spectral analysis (n={n})")

    if remove_dc:
        sig = sig - np.mean(sig)

    w, wstats = make_window(window, n, kaiser_beta=kaiser_beta)
    xw = sig * w
    spec = np.fft.rfft(xw)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))

    # One-sided scaling factor: 1 for DC and Nyquist (if even), 2 for interior bins.
    scale_onesided = np.full(spec.shape[0], 2.0, dtype=np.float64)
    scale_onesided[0] = 1.0
    if n % 2 == 0:
        scale_onesided[-1] = 1.0

    mag_raw = np.abs(spec)
    mag_linear = (scale_onesided * mag_raw) / (float(n) * wstats.coherent_gain)
    power_rms = (scale_onesided * (mag_raw * mag_raw)) / (
        float(n) * float(n) * wstats.noise_power_gain
    )
    mag_db = 20.0 * np.log10(np.maximum(mag_linear, 1e-15))

    return SpectrumResult(
        freqs=freqs,
        mag_linear=mag_linear,
        power_rms=power_rms,
        mag_db=mag_db,
        sample_rate=float(sample_rate),
        n_fft=n,
        df_hz=float(sample_rate) / float(n),
        window=wstats,
    )


def interpolate_peak(
    freqs: np.ndarray,
    mag_linear: np.ndarray,
    peak_bin: int,
    log_interp: bool = True,
) -> tuple[float, float, float]:
    """Parabolic sub-bin interpolation around peak_bin.

    Returns (interpolated_freq_hz, interpolated_mag_linear, delta_bins).
    Using log-magnitude quadratic interpolation is highly accurate for Gaussian-like
    main lobes such as Blackman-Harris 7-term.
    """
    n_bins = mag_linear.shape[0]
    if peak_bin <= 0 or peak_bin >= n_bins - 1:
        return float(freqs[peak_bin]), float(mag_linear[peak_bin]), 0.0

    y_m1 = float(mag_linear[peak_bin - 1])
    y_0 = float(mag_linear[peak_bin])
    y_p1 = float(mag_linear[peak_bin + 1])

    if log_interp:
        eps = 1e-18
        alpha = float(np.log(max(y_m1, eps)))
        beta = float(np.log(max(y_0, eps)))
        gamma = float(np.log(max(y_p1, eps)))
    else:
        alpha, beta, gamma = y_m1, y_0, y_p1

    denom = alpha - 2.0 * beta + gamma
    if abs(denom) < 1e-18:
        delta = 0.0
    else:
        delta = 0.5 * (alpha - gamma) / denom
        delta = float(np.clip(delta, -0.5, 0.5))

    df = float(freqs[1] - freqs[0]) if n_bins > 1 else 0.0
    freq_interp = float(freqs[peak_bin]) + delta * df

    if log_interp:
        peak_val = float(np.exp(beta - 0.25 * (alpha - gamma) * delta))
    else:
        peak_val = float(beta - 0.25 * (alpha - gamma) * delta)

    return freq_interp, max(peak_val, 0.0), delta


def integrate_lobe_power(
    power_rms: np.ndarray,
    center_bin: int,
    half_width_bins: int,
) -> float:
    """Integrate Parseval-calibrated mean-square power over a tone's main lobe."""
    n_bins = power_rms.shape[0]
    lo = max(1, center_bin - half_width_bins)
    hi = min(n_bins - 1, center_bin + half_width_bins)
    if hi < lo:
        return 0.0
    return float(np.sum(power_rms[lo : hi + 1]))


def ensure_2d(signal: np.ndarray) -> np.ndarray:
    """Ensure audio array has shape (n_samples, n_channels) in float64."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, np.newaxis]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Audio signal must be 1D or 2D, got shape {arr.shape}")


def power_to_dbfs_sine(power_rms: float, floor_db: float = -240.0) -> float:
    """Convert sine RMS^2 power to dBFS (0 dBFS == peak 1.0 sine == RMS^2 of 0.5)."""
    if power_rms <= 0.0:
        return floor_db
    return float(max(10.0 * np.log10(2.0 * power_rms), floor_db))


def linear_to_db(value: float, floor_db: float = -240.0) -> float:
    """Convert linear amplitude ratio to dB safely."""
    if value <= 0.0:
        return floor_db
    return float(max(20.0 * np.log10(value), floor_db))
