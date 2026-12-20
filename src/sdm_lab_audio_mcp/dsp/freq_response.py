"""Logarithmic sine-sweep frequency response measurement via Farina deconvolution.

Extracts the linear transfer function H(f) free of harmonic distortion precursors,
evaluates exact magnitude deviations at user-specified checkpoints (e.g. 20 kHz, 40 kHz,
80 kHz, 160 kHz), and computes passband ripple, -3 dB corner, and IR peak latency.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sdm_lab_audio_mcp.audio.generator import generate_log_sweep
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d
from sdm_lab_audio_mcp.models import Anomaly

DEFAULT_FR_CHECKPOINTS_HZ: tuple[float, ...] = (
    20.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1000.0,
    2000.0,
    5000.0,
    10000.0,
    15000.0,
    20000.0,
    22050.0,
    24000.0,
    40000.0,
    80000.0,
    160000.0,
)


def _deconvolve_sweep_channel(
    meas: np.ndarray,
    ref: np.ndarray,
    sample_rate: int,
    f_start_hz: float,
    f_end_hz: float,
    ir_pre_ms: float = 40.0,
    ir_post_ms: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Farina regularized deconvolution of a logarithmic sweep.

    Returns (freqs, mag_db, ir_windowed, latency_ms).
    """
    n_meas = meas.shape[0]
    n_ref = ref.shape[0]
    n_fft = 1 << int(np.ceil(np.log2(max(n_meas + n_ref, 2048))))

    Y = np.fft.rfft(meas - float(np.mean(meas)), n=n_fft)
    X = np.fft.rfft(ref - float(np.mean(ref)), n=n_fft)
    freqs_full = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    # Band-aware Tikhonov regularization: ultra-small inside sweep range so stopbands down to
    # -140 dB remain accurate, smoothly increasing outside [f_start_hz, f_end_hz].
    x_pow = np.abs(X) ** 2
    in_sweep = (freqs_full >= f_start_hz * 0.9) & (freqs_full <= f_end_hz * 1.05)
    median_in = float(np.median(x_pow[in_sweep])) if np.any(in_sweep) else float(np.max(x_pow))
    reg = np.where(in_sweep, median_in * 1e-11, max(median_in * 1e-3, 1e-18))

    H_raw = (Y * np.conj(X)) / (x_pow + reg)
    ir = np.fft.irfft(H_raw, n=n_fft)

    # Locate the linear impulse response peak (in the causal first half, or small negative lag)
    peak_idx = int(np.argmax(np.abs(ir)))
    # Convert circular index to signed lag in samples
    lag_samples = peak_idx if peak_idx <= n_fft // 2 else (peak_idx - n_fft)
    latency_ms = 1000.0 * lag_samples / float(sample_rate)

    # Window around the linear IR peak to separate linear response from Farina harmonic precursors
    # (which sit at negative times T * ln(k) / ln(f2/f1) ahead of peak_idx)
    pre_n = max(16, int(round(sample_rate * ir_pre_ms / 1000.0)))
    post_n = max(32, int(round(sample_rate * ir_post_ms / 1000.0)))
    # Keep window shorter than harmonic H2 separation so H2 never leaks into linear FR!
    sweep_dur_s = n_ref / float(sample_rate)
    if f_end_hz > f_start_hz * 2.0:
        h2_sep_s = sweep_dur_s * np.log(2.0) / np.log(f_end_hz / f_start_hz)
        pre_n = min(pre_n, max(16, int(round(0.45 * h2_sep_s * sample_rate))))

    win_len = pre_n + post_n
    # Extract circularly around peak_idx
    idxs = (np.arange(-pre_n, post_n) + peak_idx) % n_fft
    ir_seg = ir[idxs].copy()

    # Smooth Tukey-like fade on the outer 15% of the IR gate
    fade_pre = max(4, pre_n // 5)
    fade_post = max(4, post_n // 5)
    ir_seg[:fade_pre] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_pre) / float(fade_pre)))
    ir_seg[-fade_post:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_post) / float(fade_post)))

    # High-resolution FFT of the clean linear impulse response (at least 32768 bins for sharp 20 Hz resolution)
    n_ir_fft = max(32768, 1 << int(np.ceil(np.log2(max(win_len * 2, 1024)))))
    H_clean = np.fft.rfft(ir_seg, n=n_ir_fft)
    freqs = np.fft.rfftfreq(n_ir_fft, d=1.0 / float(sample_rate))
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H_clean), 1e-12))

    return freqs, mag_db, ir_seg, latency_ms


def _eval_at_freq(freqs: np.ndarray, mag_db: np.ndarray, target_hz: float, frac_bw: float = 0.015) -> float:
    """Evaluate magnitude response at target_hz using narrow log-band averaging (±1.5%)."""
    lo = target_hz * (1.0 - frac_bw)
    hi = target_hz * (1.0 + frac_bw)
    mask = (freqs >= lo) & (freqs <= hi)
    if np.count_nonzero(mask) >= 2:
        # Power average in linear domain for unbiased local level
        lin_pow = 10.0 ** (mag_db[mask] / 10.0)
        return float(10.0 * np.log10(max(float(np.mean(lin_pow)), 1e-24)))
    return float(np.interp(target_hz, freqs, mag_db))


def measure_log_sweep_response(
    measured_signal: np.ndarray,
    sample_rate: int,
    f_start_hz: float = 20.0,
    f_end_hz: float | None = None,
    sweep_duration_s: float | None = None,
    reference_signal: np.ndarray | None = None,
    ref_freq_hz: float = 1000.0,
    checkpoints_hz: list[float] | None = None,
    passband_hz: tuple[float, float] = (20.0, 20000.0),
    passband_warn_db: float = 0.5,
    sweep_amplitude_dbfs: float = -3.0,
    sweep_fade_ms: float = 5.0,
) -> dict[str, Any]:
    """Measure Frequency Response deviations at specified checkpoints from a logarithmic sine sweep."""
    meas_arr = ensure_2d(measured_signal)
    sr = int(sample_rate)
    nyquist = sr * 0.5

    eff_f_end = float(f_end_hz) if f_end_hz is not None else min(nyquist * 0.94, 90000.0 if nyquist > 48000 else nyquist * 0.94)
    if eff_f_end >= nyquist:
        eff_f_end = nyquist * 0.96
    if f_start_hz <= 0 or eff_f_end <= f_start_hz:
        raise ValueError(f"Invalid sweep range [{f_start_hz}, {eff_f_end}] Hz for fs={sr}")

    if reference_signal is not None:
        ref_arr = ensure_2d(reference_signal)
    else:
        dur_s = float(sweep_duration_s) if sweep_duration_s is not None else (meas_arr.shape[0] / float(sr))
        ref_arr = generate_log_sweep(
            duration_s=dur_s,
            sample_rate=sr,
            f_start_hz=f_start_hz,
            f_end_hz=eff_f_end,
            amplitude_dbfs=sweep_amplitude_dbfs,
            channels=meas_arr.shape[1],
            fade_ms=sweep_fade_ms,
        )

    raw_cps = list(checkpoints_hz) if checkpoints_hz is not None else list(DEFAULT_FR_CHECKPOINTS_HZ)
    valid_cps = sorted(
        {float(f) for f in raw_cps if f_start_hz * 0.95 <= float(f) <= min(eff_f_end * 1.02, nyquist * 0.98)}
    )

    per_channel: list[dict[str, Any]] = []
    anomalies: list[Anomaly] = []
    plot_freqs: np.ndarray | None = None
    plot_rel_db: np.ndarray | None = None
    plot_ir: np.ndarray | None = None

    for ch in range(meas_arr.shape[1]):
        ref_ch = ref_arr[:, min(ch, ref_arr.shape[1] - 1)]
        freqs, mag_db, ir_seg, latency_ms = _deconvolve_sweep_channel(
            meas_arr[:, ch],
            ref_ch,
            sample_rate=sr,
            f_start_hz=f_start_hz,
            f_end_hz=eff_f_end,
        )
        ref_level = _eval_at_freq(freqs, mag_db, ref_freq_hz)
        rel_db = mag_db - ref_level

        if ch == 0:
            plot_freqs = freqs
            plot_rel_db = rel_db
            plot_ir = ir_seg

        cp_list: list[dict[str, float]] = []
        cp_map: dict[str, float] = {}
        for fc in valid_cps:
            dev = round(_eval_at_freq(freqs, rel_db, fc), 3)
            cp_list.append({"freq_hz": fc, "deviation_db": dev})
            key = f"{int(fc)}" if fc.is_integer() else f"{fc:g}"
            cp_map[key] = dev

        # Passband ripple in [passband_hz[0], min(passband_hz[1], eff_f_end)]
        pb_lo = max(passband_hz[0], f_start_hz * 1.05)
        pb_hi = min(passband_hz[1], eff_f_end * 0.98, nyquist * 0.96)
        pb_mask = (freqs >= pb_lo) & (freqs <= pb_hi)
        if np.any(pb_mask):
            pb_vals = rel_db[pb_mask]
            pb_min = round(float(np.min(pb_vals)), 3)
            pb_max = round(float(np.max(pb_vals)), 3)
            pb_ripple = round(float(np.max(np.abs(pb_vals))), 3)
        else:
            pb_min = pb_max = pb_ripple = 0.0

        # -3 dB upper cutoff frequency above ref_freq_hz
        above_ref = (freqs >= ref_freq_hz) & (freqs <= eff_f_end)
        f_minus_3db: float | None = None
        if np.any(above_ref):
            f_a = freqs[above_ref]
            r_a = rel_db[above_ref]
            below = np.flatnonzero(r_a <= -3.0)
            if below.size > 0:
                f_minus_3db = round(float(f_a[int(below[0])]), 2)

        dev_20k = round(_eval_at_freq(freqs, rel_db, 20000.0), 3) if eff_f_end >= 20000.0 else None

        if pb_ripple > passband_warn_db:
            anomalies.append(
                Anomaly(
                    kind="freq_response_deviation",
                    severity="critical" if pb_ripple > 3.0 else "warn",
                    level_db=pb_ripple,
                    channel=ch,
                    details=(
                        f"Passband ({pb_lo:.0f}–{pb_hi:.0f} Hz) deviation on ch{ch}: "
                        f"max |Δ| = {pb_ripple:.2f} dB (min={pb_min:+.2f}, max={pb_max:+.2f} dB)"
                    ),
                )
            )

        per_channel.append(
            {
                "channel": ch,
                "ref_freq_hz": ref_freq_hz,
                "ref_gain_db": round(ref_level, 3),
                "latency_ms": round(latency_ms, 3),
                "passband_min_db": pb_min,
                "passband_max_db": pb_max,
                "passband_max_abs_dev_db": pb_ripple,
                "deviation_at_20khz_db": dev_20k,
                "f_minus_3db_hz": f_minus_3db,
                "checkpoints": cp_list,
                "deviations_by_freq_hz": cp_map,
            }
        )

    primary = per_channel[0]
    worst_ripple = max(c["passband_max_abs_dev_db"] for c in per_channel)
    return {
        "metrics": {
            "f_start_hz": f_start_hz,
            "f_end_hz": round(eff_f_end, 1),
            "ref_freq_hz": ref_freq_hz,
            "latency_ms": primary["latency_ms"],
            "passband_max_abs_dev_db": worst_ripple,
            "deviation_at_20khz_db": primary["deviation_at_20khz_db"],
            "f_minus_3db_hz": primary["f_minus_3db_hz"],
            "checkpoints": primary["checkpoints"],
            "deviations_by_freq_hz": primary["deviations_by_freq_hz"],
            "per_channel": per_channel,
        },
        "anomalies": anomalies,
        "plot_data": {
            "freqs": plot_freqs,
            "rel_db": plot_rel_db,
            "ir": plot_ir,
            "sample_rate": sr,
            "f_start_hz": f_start_hz,
            "f_end_hz": eff_f_end,
            "checkpoints": primary["checkpoints"],
        },
    }
