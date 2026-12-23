"""Non-harmonic spur finder with Welch PSD averaging, log2(f) NTF slope detrending & Q-factor filter.

Eliminates false `hf_needle` / `idle_tone` alerts on steep 7th-order Sigma-Delta NTF slopes
(40+ dB/oct at 130-160 kHz) while accurately detecting genuine narrowband coherent idle tones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import welch

from sdm_lab_audio_mcp.dsp.windowing import (
    SpectrumResult,
    compute_rfft_spectrum,
    ensure_2d,
    integrate_lobe_power,
    interpolate_peak,
    make_window,
    power_to_dbfs_sine,
)
from sdm_lab_audio_mcp.models import Anomaly

MAINS_BASE_FREQS = (50.0, 60.0)


@dataclass(frozen=True)
class SpurFinding:
    """Single detected non-harmonic spectral spur."""

    channel: int
    frequency_hz: float
    level_dbfs: float
    local_floor_dbfs: float
    prominence_db: float
    q_factor: float
    kind: str  # idle_tone | hf_needle | mains_hum | spur


def _classify_spur(freq_hz: float, in_band_upper_hz: float = 20000.0) -> str:
    for base in MAINS_BASE_FREQS:
        for mult in (1, 2, 3):
            if abs(freq_hz - base * mult) <= 1.5:
                return "mains_hum"
    if freq_hz > in_band_upper_hz:
        return "hf_needle" if freq_hz >= 24000.0 else "idle_tone"
    return "idle_tone"


def _log_detrended_prominence_and_q(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    valid_mask: np.ndarray,
    b: int,
    hw: int,
    df_hz: float,
) -> tuple[float, float, float]:
    """Fit local log2(f) linear trend on shoulders around bin `b` and estimate Q = f0 / BW_3dB.

    Returns (trend_db_at_b, excess_over_trend_db, q_factor).
    """
    n_bins = freqs.shape[0]
    excl = max(3, hw + 2)
    half_span = max(24, hw * 6)
    lo = max(1, b - half_span)
    hi = min(n_bins - 1, b + half_span)

    idx_range = np.arange(lo, hi + 1)
    shoulder_mask = valid_mask[idx_range] & (np.abs(idx_range - b) >= excl)
    sh_bins = idx_range[shoulder_mask]
    if sh_bins.size < 6:
        # Fallback if near Nyquist/DC edge
        sh_bins = idx_range[np.abs(idx_range - b) >= excl]
    if sh_bins.size < 4:
        return float(mag_db[b]), 0.0, 0.0

    # Robust OLS in log2(f) after trimming top 10% outlier bins (other nearby spurs)
    sh_y = mag_db[sh_bins]
    sh_x = np.log2(np.maximum(freqs[sh_bins], 1e-6))
    p90 = float(np.percentile(sh_y, 90.0))
    keep = sh_y <= p90 + 0.5
    if np.count_nonzero(keep) >= 4:
        sh_x = sh_x[keep]
        sh_y = sh_y[keep]

    # Fit y = slope * log2(f) + intercept
    x_mean = float(np.mean(sh_x))
    y_mean = float(np.mean(sh_y))
    dx = sh_x - x_mean
    denom = float(np.dot(dx, dx))
    slope = float(np.dot(dx, sh_y - y_mean) / denom) if denom > 1e-12 else 0.0
    intercept = y_mean - slope * x_mean

    f_b = max(float(freqs[b]), 1e-6)
    trend_b = slope * float(np.log2(f_b)) + intercept
    excess_b = float(mag_db[b] - trend_b)

    # Estimate -3 dB bandwidth around bin `b` on the detrended peak
    target_3db = excess_b - 3.0
    # Walk left until detrended curve drops below target_3db
    left_dist = 0.5
    for step in range(1, max(4, hw * 3) + 1):
        bi = b - step
        if bi <= 0:
            left_dist = float(step)
            break
        val_i = float(mag_db[bi] - (slope * float(np.log2(max(freqs[bi], 1e-6))) + intercept))
        if val_i <= target_3db:
            prev_i = float(mag_db[bi + 1] - (slope * float(np.log2(max(freqs[bi + 1], 1e-6))) + intercept))
            frac = (prev_i - target_3db) / max(prev_i - val_i, 1e-9)
            left_dist = (step - 1) + float(np.clip(frac, 0.0, 1.0))
            break
        left_dist = float(step)

    right_dist = 0.5
    for step in range(1, max(4, hw * 3) + 1):
        bi = b + step
        if bi >= n_bins - 1:
            right_dist = float(step)
            break
        val_i = float(mag_db[bi] - (slope * float(np.log2(max(freqs[bi], 1e-6))) + intercept))
        if val_i <= target_3db:
            prev_i = float(mag_db[bi - 1] - (slope * float(np.log2(max(freqs[bi - 1], 1e-6))) + intercept))
            frac = (prev_i - target_3db) / max(prev_i - val_i, 1e-9)
            right_dist = (step - 1) + float(np.clip(frac, 0.0, 1.0))
            break
        right_dist = float(step)

    bw_3db_hz = max((left_dist + right_dist) * df_hz, df_hz * 0.5)
    q_factor = f_b / bw_3db_hz
    return float(trend_b), float(excess_b), float(q_factor)


def detect_spurs_channel(
    spec: SpectrumResult,
    channel: int = 0,
    fundamental_hz: float | None = None,
    max_harmonics: int = 10,
    band_hz: tuple[float, float] | None = None,
    prominence_db: float = 12.0,
    min_level_dbfs: float = -135.0,
    top_n: int = 15,
    in_band_upper_hz: float = 20000.0,
    extra_excluded_hz: list[float] | None = None,
    cfar_false_alarm_prob: float = 1e-3,
    min_hf_q: float = 200.0,
    use_cfar: bool = True,
) -> list[SpurFinding]:
    """Detect narrowband non-harmonic spurs on a single channel spectrum with log2(f) NTF detrending & Q check."""
    freqs = spec.freqs
    n_bins = freqs.shape[0]
    hw = spec.window.main_lobe_half_width
    nyquist = spec.sample_rate * 0.5

    f_lo = band_hz[0] if band_hz is not None else max(20.0, spec.df_hz * (hw + 2))
    f_hi = band_hz[1] if band_hz is not None else nyquist * 0.98

    valid_mask = (freqs >= f_lo) & (freqs <= f_hi)
    valid_mask[: min(n_bins, hw + 2)] = False

    excluded_freqs: list[float] = []
    if fundamental_hz is not None and fundamental_hz > 0:
        for h in range(1, max_harmonics + 1):
            fh = fundamental_hz * h
            if fh < nyquist:
                excluded_freqs.append(fh)
    if extra_excluded_hz:
        excluded_freqs.extend(f for f in extra_excluded_hz if 0 < f < nyquist)

    for ef in excluded_freqs:
        center = int(round(ef / spec.df_hz))
        lo = max(0, center - hw - 1)
        hi = min(n_bins - 1, center + hw + 1)
        valid_mask[lo : hi + 1] = False

    mag_db = spec.mag_db.copy()
    valid_indices = np.flatnonzero(valid_mask)
    if valid_indices.size < 16:
        return []

    # Fast pre-screening via rolling median filter, followed by exact log2(f) NTF slope regression & Q check
    kernel_bins = max(31, hw * 8 + 1)
    if kernel_bins % 2 == 0:
        kernel_bins += 1
    kernel_bins = min(kernel_bins, max(5, (n_bins // 4) | 1))

    if use_cfar:
        eff_bins = max(16.0, float(valid_indices.size) / max(spec.window.enbw_bins, 1.0))
        cfar_db = float(10.0 * np.log10(np.log(eff_bins / max(cfar_false_alarm_prob, 1e-9)) / np.log(2.0)))
        effective_prominence_db = max(float(prominence_db), cfar_db)
    else:
        effective_prominence_db = float(prominence_db)

    global_med = float(np.median(mag_db[valid_indices]))
    floor_input = np.where(valid_mask, mag_db, global_med)
    local_floor_db = median_filter(floor_input, size=kernel_bins, mode="nearest")

    # Pre-screen with 3 dB slack so sloped regions don't miss real spurs before exact log-f detrending
    pre_thr = max(6.0, effective_prominence_db - 3.0)
    candidate_mask = valid_mask & ((mag_db - local_floor_db) >= pre_thr) & (mag_db >= min_level_dbfs)
    cand_bins = np.flatnonzero(candidate_mask)
    if cand_bins.size == 0:
        return []

    order = cand_bins[np.argsort(mag_db[cand_bins])[::-1]]
    suppressed = np.zeros(n_bins, dtype=bool)
    findings: list[SpurFinding] = []

    for b in order:
        if suppressed[b]:
            continue
        if 0 < b < n_bins - 1 and (mag_db[b] < mag_db[b - 1] or mag_db[b] < mag_db[b + 1]):
            continue

        # Exact local log2(f) NTF-slope detrending & Q-factor selectivity check
        trend_db, excess_db, q_val = _log_detrended_prominence_and_q(
            freqs, mag_db, valid_mask, int(b), hw=hw, df_hz=spec.df_hz
        )
        if excess_db < effective_prominence_db:
            continue

        freq_hz, _, _ = interpolate_peak(freqs, spec.mag_linear, int(b), log_interp=True)
        # Apply Q >= min_hf_q (default 200) for ultrasonic / NTF slope region (> 20 kHz),
        # capped only by the window's resolution-limited Q for an ideal single-tone sinusoid.
        if freq_hz > in_band_upper_hz:
            max_coherent_q = freq_hz / max(3.2 * spec.df_hz, 1e-6)
            eff_min_q = min(min_hf_q, max_coherent_q)
            if q_val < eff_min_q:
                continue

        lobe_power = integrate_lobe_power(spec.power_rms, int(b), hw)
        level_dbfs = power_to_dbfs_sine(lobe_power)
        if level_dbfs < min_level_dbfs:
            continue

        findings.append(
            SpurFinding(
                channel=channel,
                frequency_hz=round(freq_hz, 3),
                level_dbfs=round(level_dbfs, 2),
                local_floor_dbfs=round(trend_db, 2),
                prominence_db=round(excess_db, 2),
                q_factor=round(q_val, 1),
                kind=_classify_spur(freq_hz, in_band_upper_hz=in_band_upper_hz),
            )
        )

        lo = max(0, int(b) - hw - 2)
        hi = min(n_bins - 1, int(b) + hw + 2)
        suppressed[lo : hi + 1] = True

        if len(findings) >= top_n:
            break

    return findings


def detect_spurs_welch_channel(
    x: np.ndarray,
    sample_rate: float,
    channel: int = 0,
    fundamental_hz: float | None = None,
    max_harmonics: int = 10,
    band_hz: tuple[float, float] | None = None,
    prominence_db: float = 12.0,
    min_level_dbfs: float = -135.0,
    top_n: int = 15,
    in_band_upper_hz: float = 20000.0,
    extra_excluded_hz: list[float] | None = None,
    min_segments: int = 16,
    min_hf_q: float = 200.0,
    window: str = "bh7",
) -> list[SpurFinding]:
    """Detect non-harmonic spurs on a time-domain signal using >=16-segment averaged Welch PSD + log-f detrending.

    Welch averaging reduces stochastic noise-bin variance to < 1.2 dB so steep 7th-order NTF slopes
    (42+ dB/oct) produce zero false `hf_needle` alerts while coherent tones stand out sharply.
    """
    sig = np.asarray(x, dtype=np.float64)
    n = sig.shape[0]
    if n < 1024:
        spec = compute_rfft_spectrum(sig, sample_rate, window=window, remove_dc=True)
        return detect_spurs_channel(
            spec,
            channel=channel,
            fundamental_hz=fundamental_hz,
            max_harmonics=max_harmonics,
            band_hz=band_hz,
            prominence_db=prominence_db,
            min_level_dbfs=min_level_dbfs,
            top_n=top_n,
            in_band_upper_hz=in_band_upper_hz,
            extra_excluded_hz=extra_excluded_hz,
            min_hf_q=min_hf_q,
        )

    # Choose largest power-of-two nperseg that yields >= min_segments with 50% overlap:
    # segments = floor((n - nperseg) / (nperseg / 2)) + 1 >= 16 => nperseg <= 2*n / 17
    max_nperseg = int((2 * n) / max(min_segments + 1, 2))
    nperseg = 1 << int(np.floor(np.log2(max(256, max_nperseg))))
    # Cap nperseg at 131072 for fast execution on DSD256/512 while preserving sharp Q >= 200 resolution!
    nperseg = min(131072, max(256, nperseg))
    actual_segments = max(1, (2 * n) // nperseg - 1)

    w, wstats = make_window(window, nperseg)
    sig_zero = sig - float(np.mean(sig))
    # scaling='spectrum' gives mean-square power per bin (sum == rms^2, coherent sine peak == A^2/2)
    freqs, pxx = welch(
        sig_zero,
        fs=float(sample_rate),
        window=w,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="spectrum",
        detrend=False,
    )
    # Convert bin power to sine-peak amplitude equivalent: mag_linear = sqrt(2 * pxx)
    mag_lin = np.sqrt(np.maximum(2.0 * pxx, 0.0))
    mag_db = 10.0 * np.log10(np.maximum(2.0 * pxx, 1e-30))

    # Build SpectrumResult-compatible object; with >= 16 averages variance < 1.2 dB -> no giant Rayleigh CFAR needed
    welch_spec = SpectrumResult(
        freqs=freqs,
        mag_linear=mag_lin,
        power_rms=pxx / max(wstats.enbw_bins, 1.0),
        mag_db=mag_db,
        sample_rate=float(sample_rate),
        n_fft=nperseg,
        df_hz=float(sample_rate) / float(nperseg),
        window=wstats,
    )
    # For >= 16 averaged Welch segments, chi-squared(2*K) tail is tiny (< 5 dB even at 100k bins),
    # so `prominence_db=12.0` directly gives < 1e-9 false alarm rate without masking real +12 dB spurs!
    use_cfar = actual_segments < 12
    return detect_spurs_channel(
        welch_spec,
        channel=channel,
        fundamental_hz=fundamental_hz,
        max_harmonics=max_harmonics,
        band_hz=band_hz,
        prominence_db=prominence_db,
        min_level_dbfs=min_level_dbfs,
        top_n=top_n,
        in_band_upper_hz=in_band_upper_hz,
        extra_excluded_hz=extra_excluded_hz,
        min_hf_q=min_hf_q,
        use_cfar=use_cfar,
    )


def detect_spurs(
    signal: np.ndarray,
    sample_rate: float,
    fundamental_hz: float | None = None,
    max_harmonics: int = 10,
    band_hz: tuple[float, float] | None = None,
    prominence_db: float = 12.0,
    min_level_dbfs: float = -135.0,
    top_n: int = 15,
    window: str = "bh7",
    extra_excluded_hz: list[float] | None = None,
    min_hf_q: float = 200.0,
) -> dict[str, Any]:
    """Detect non-harmonic spurs across all channels using Welch-averaged log-f detrended PSD."""
    arr = ensure_2d(signal)
    all_findings: list[SpurFinding] = []
    for ch in range(arr.shape[1]):
        ch_spurs = detect_spurs_welch_channel(
            arr[:, ch],
            sample_rate=sample_rate,
            channel=ch,
            fundamental_hz=fundamental_hz,
            max_harmonics=max_harmonics,
            band_hz=band_hz,
            prominence_db=prominence_db,
            min_level_dbfs=min_level_dbfs,
            top_n=top_n,
            extra_excluded_hz=extra_excluded_hz,
            min_hf_q=min_hf_q,
            window=window,
        )
        all_findings.extend(ch_spurs)

    all_findings.sort(key=lambda s: s.level_dbfs, reverse=True)
    top_findings = all_findings[:top_n]

    anomalies: list[Anomaly] = []
    for sp in top_findings:
        sev = "critical" if sp.level_dbfs > -70.0 else ("warn" if sp.level_dbfs > -105.0 else "info")
        anomalies.append(
            Anomaly(
                kind=sp.kind,
                severity=sev,
                frequency_hz=sp.frequency_hz,
                level_db=sp.level_dbfs,
                channel=sp.channel,
                details=(
                    f"{sp.kind} at {sp.frequency_hz:.2f} Hz: {sp.level_dbfs:.2f} dBFS "
                    f"(+{sp.prominence_db:.1f} dB over NTF trend {sp.local_floor_dbfs:.1f} dBFS, Q={sp.q_factor:.0f})"
                ),
            )
        )

    return {
        "spur_count": len(all_findings),
        "worst_spur_dbfs": top_findings[0].level_dbfs if top_findings else None,
        "worst_spur_hz": top_findings[0].frequency_hz if top_findings else None,
        "spurs": [
            {
                "channel": s.channel,
                "frequency_hz": s.frequency_hz,
                "level_dbfs": s.level_dbfs,
                "prominence_db": s.prominence_db,
                "q_factor": s.q_factor,
                "kind": s.kind,
            }
            for s in top_findings
        ],
        "anomalies": anomalies,
    }
