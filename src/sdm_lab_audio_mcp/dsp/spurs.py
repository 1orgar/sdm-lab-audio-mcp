"""Non-harmonic spur finder for idle tones, HF needles, and clock/mains leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import median_filter

from sdm_lab_audio_mcp.dsp.windowing import (
    SpectrumResult,
    compute_rfft_spectrum,
    ensure_2d,
    integrate_lobe_power,
    interpolate_peak,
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
    kind: str  # idle_tone | hf_needle | mains_hum | spur


def _classify_spur(freq_hz: float, in_band_upper_hz: float = 20000.0) -> str:
    for base in MAINS_BASE_FREQS:
        for mult in (1, 2, 3):
            if abs(freq_hz - base * mult) <= 1.5:
                return "mains_hum"
    if freq_hz > in_band_upper_hz:
        return "hf_needle" if freq_hz >= 24000.0 else "idle_tone"
    return "idle_tone"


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
) -> list[SpurFinding]:
    """Detect narrowband non-harmonic spurs on a single channel spectrum."""
    freqs = spec.freqs
    n_bins = freqs.shape[0]
    hw = spec.window.main_lobe_half_width
    nyquist = spec.sample_rate * 0.5

    f_lo = band_hz[0] if band_hz is not None else max(20.0, spec.df_hz * (hw + 2))
    f_hi = band_hz[1] if band_hz is not None else nyquist * 0.98

    valid_mask = (freqs >= f_lo) & (freqs <= f_hi)
    # Exclude DC lobe explicitly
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

    # Estimate local noise floor in dB using rolling median filter wider than main lobe.
    kernel_bins = max(31, hw * 8 + 1)
    if kernel_bins % 2 == 0:
        kernel_bins += 1
    kernel_bins = min(kernel_bins, max(5, (n_bins // 4) | 1))

    # Work on dB magnitude; fill excluded lobes with surrounding median so they don't bias floor.
    mag_db = spec.mag_db.copy()
    valid_indices = np.flatnonzero(valid_mask)
    if valid_indices.size < 16:
        return []

    # Adaptive Rayleigh CFAR floor prevents single-FFT broadband noise tails from false-triggering
    # at high sample rates (192/384 kHz -> 100k+ FFT bins).
    eff_bins = max(16.0, float(valid_indices.size) / max(spec.window.enbw_bins, 1.0))
    cfar_db = float(10.0 * np.log10(np.log(eff_bins / max(cfar_false_alarm_prob, 1e-9)) / np.log(2.0)))
    effective_prominence_db = max(float(prominence_db), cfar_db)

    global_med = float(np.median(mag_db[valid_indices]))
    floor_input = np.where(valid_mask, mag_db, global_med)
    local_floor_db = median_filter(floor_input, size=kernel_bins, mode="nearest")

    excess_db = mag_db - local_floor_db
    candidate_mask = (
        valid_mask & (excess_db >= effective_prominence_db) & (mag_db >= min_level_dbfs)
    )
    cand_bins = np.flatnonzero(candidate_mask)
    if cand_bins.size == 0:
        return []

    # Sort candidates by descending magnitude and perform greedy non-maximum suppression
    # over +/- (hw + 2) bins so each spur main lobe is reported once.
    order = cand_bins[np.argsort(mag_db[cand_bins])[::-1]]
    suppressed = np.zeros(n_bins, dtype=bool)
    findings: list[SpurFinding] = []

    for b in order:
        if suppressed[b]:
            continue
        # Ensure local maximum among immediate neighbors
        if 0 < b < n_bins - 1 and (mag_db[b] < mag_db[b - 1] or mag_db[b] < mag_db[b + 1]):
            continue

        freq_hz, _, _ = interpolate_peak(freqs, spec.mag_linear, int(b), log_interp=True)
        lobe_power = integrate_lobe_power(spec.power_rms, int(b), hw)
        level_dbfs = power_to_dbfs_sine(lobe_power)
        if level_dbfs < min_level_dbfs:
            continue

        floor_here = float(local_floor_db[b])
        prom = float(mag_db[b] - floor_here)
        if prom < effective_prominence_db:
            continue

        findings.append(
            SpurFinding(
                channel=channel,
                frequency_hz=round(freq_hz, 3),
                level_dbfs=round(level_dbfs, 2),
                local_floor_dbfs=round(floor_here, 2),
                prominence_db=round(prom, 2),
                kind=_classify_spur(freq_hz, in_band_upper_hz=in_band_upper_hz),
            )
        )

        lo = max(0, int(b) - hw - 2)
        hi = min(n_bins - 1, int(b) + hw + 2)
        suppressed[lo : hi + 1] = True

        if len(findings) >= top_n:
            break

    return findings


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
) -> dict[str, Any]:
    """Detect non-harmonic spurs across all channels and format compact report + anomalies."""
    arr = ensure_2d(signal)
    all_findings: list[SpurFinding] = []
    for ch in range(arr.shape[1]):
        spec = compute_rfft_spectrum(arr[:, ch], sample_rate, window=window, remove_dc=True)
        ch_spurs = detect_spurs_channel(
            spec,
            channel=ch,
            fundamental_hz=fundamental_hz,
            max_harmonics=max_harmonics,
            band_hz=band_hz,
            prominence_db=prominence_db,
            min_level_dbfs=min_level_dbfs,
            top_n=top_n,
            extra_excluded_hz=extra_excluded_hz,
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
                    f"(+{sp.prominence_db:.1f} dB over local floor {sp.local_floor_dbfs:.1f} dBFS)"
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
                "kind": s.kind,
            }
            for s in top_findings
        ],
        "anomalies": anomalies,
    }
