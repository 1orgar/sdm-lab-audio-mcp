"""Deterministic double-precision test signal generators for audio & SDM testing."""

from __future__ import annotations

import numpy as np


def _db_to_linear(dbfs: float) -> float:
    return float(10.0 ** (dbfs / 20.0))


def _apply_fade(sig: np.ndarray, sample_rate: float, fade_ms: float) -> np.ndarray:
    if fade_ms <= 0.0:
        return sig
    fade_n = min(sig.shape[0] // 2, int(round(sample_rate * fade_ms / 1000.0)))
    if fade_n <= 1:
        return sig
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n, dtype=np.float64) / float(fade_n)))
    out = sig.copy()
    out[:fade_n] *= ramp[:, np.newaxis]
    out[-fade_n:] *= ramp[::-1, np.newaxis]
    return out


def _broadcast_channels(mono: np.ndarray, channels: int) -> np.ndarray:
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    return np.tile(mono[:, np.newaxis], (1, channels))


def generate_sine(
    freq_hz: float,
    duration_s: float,
    sample_rate: int,
    amplitude_dbfs: float = -1.0,
    channels: int = 2,
    phase_rad: float = 0.0,
    fade_ms: float = 0.0,
) -> np.ndarray:
    """Generate a double-precision full-scale-referenced sine wave (n_samples, channels)."""
    n = int(round(duration_s * sample_rate))
    if n <= 0:
        raise ValueError("duration_s must yield at least 1 sample")
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    amp = _db_to_linear(amplitude_dbfs)
    mono = amp * np.sin(2.0 * np.pi * float(freq_hz) * t + float(phase_rad))
    out = _broadcast_channels(mono, channels)
    return _apply_fade(out, sample_rate, fade_ms)


def generate_997hz(
    duration_s: float,
    sample_rate: int,
    amplitude_dbfs: float = -1.0,
    channels: int = 2,
    fade_ms: float = 0.0,
) -> np.ndarray:
    """Generate an AES17 standard 997 Hz test tone."""
    return generate_sine(
        freq_hz=997.0,
        duration_s=duration_s,
        sample_rate=sample_rate,
        amplitude_dbfs=amplitude_dbfs,
        channels=channels,
        fade_ms=fade_ms,
    )


def generate_ccif_imd(
    duration_s: float,
    sample_rate: int,
    f1_hz: float = 19000.0,
    f2_hz: float = 20000.0,
    amplitude_dbfs: float = -1.0,
    channels: int = 2,
    fade_ms: float = 0.0,
) -> np.ndarray:
    """Generate CCIF twin-tone IMD stimulus (default 19 kHz + 20 kHz, 1:1 ratio).

    Peak of combined signal reaches `amplitude_dbfs` (each tone at amplitude_dbfs - 6.02 dB).
    """
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    amp_each = 0.5 * _db_to_linear(amplitude_dbfs)
    mono = amp_each * (
        np.sin(2.0 * np.pi * float(f1_hz) * t) + np.sin(2.0 * np.pi * float(f2_hz) * t)
    )
    out = _broadcast_channels(mono, channels)
    return _apply_fade(out, sample_rate, fade_ms)


def generate_smpte_imd(
    duration_s: float,
    sample_rate: int,
    f_low_hz: float = 60.0,
    f_high_hz: float = 7000.0,
    ratio: float = 4.0,
    amplitude_dbfs: float = -1.0,
    channels: int = 2,
    fade_ms: float = 0.0,
) -> np.ndarray:
    """Generate SMPTE IMD stimulus (default 60 Hz + 7 kHz at 4:1 amplitude ratio)."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    peak_total = _db_to_linear(amplitude_dbfs)
    amp_high = peak_total / (ratio + 1.0)
    amp_low = amp_high * ratio
    mono = amp_low * np.sin(2.0 * np.pi * float(f_low_hz) * t) + amp_high * np.sin(
        2.0 * np.pi * float(f_high_hz) * t
    )
    out = _broadcast_channels(mono, channels)
    return _apply_fade(out, sample_rate, fade_ms)


def generate_log_sweep(
    duration_s: float,
    sample_rate: int,
    f_start_hz: float = 20.0,
    f_end_hz: float = 20000.0,
    amplitude_dbfs: float = -3.0,
    channels: int = 2,
    fade_ms: float = 5.0,
) -> np.ndarray:
    """Generate a logarithmic sine sweep from f_start_hz to f_end_hz."""
    if f_start_hz <= 0 or f_end_hz <= f_start_hz:
        raise ValueError("Require 0 < f_start_hz < f_end_hz")
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    k = np.log(f_end_hz / f_start_hz) / float(duration_s)
    phase = 2.0 * np.pi * f_start_hz * (np.exp(k * t) - 1.0) / k
    mono = _db_to_linear(amplitude_dbfs) * np.sin(phase)
    out = _broadcast_channels(mono, channels)
    return _apply_fade(out, sample_rate, fade_ms)


def generate_multitone(
    freqs_hz: list[float],
    duration_s: float,
    sample_rate: int,
    amplitude_dbfs: float = -3.0,
    channels: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Generate a deterministic low-crest multitone signal."""
    if not freqs_hz:
        raise ValueError("freqs_hz must not be empty")
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs_hz))
    mono = np.zeros(n, dtype=np.float64)
    for f, ph in zip(freqs_hz, phases, strict=True):
        mono += np.sin(2.0 * np.pi * float(f) * t + float(ph))
    peak = float(np.max(np.abs(mono)))
    if peak > 0:
        mono = mono * (_db_to_linear(amplitude_dbfs) / peak)
    return _broadcast_channels(mono, channels)
