"""Live parameter/track transition diagnostics (`analyze_live_transitions`).

Pinpoints clicks, phase/delay-line jumps, hard gain steps, zero dropouts, DC steps,
HF transient bursts strictly within t_k ± 25 ms, plus per-interval steady-state SINAD/THD.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

from sdm_lab_audio_mcp.audio.dsd import demodulate_dsd_to_pcm, is_1bit_bipolar_dsd
from sdm_lab_audio_mcp.dsp.spectrogram import _quick_slice_sinad_thd
from sdm_lab_audio_mcp.dsp.windowing import (
    compute_rfft_spectrum,
    ensure_2d,
    interpolate_peak,
    linear_to_db,
)
from sdm_lab_audio_mcp.models import Anomaly


def _estimate_carrier_freq(
    x: np.ndarray,
    sr: float,
    expected_freq_hz: float | None,
) -> float | None:
    """Estimate steady carrier frequency in `x` (20 Hz..20 kHz), returning None if signal is silent/non-tonal."""
    if x.shape[0] < 64:
        return expected_freq_hz
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-5:
        return None

    win = "bh7" if x.shape[0] >= 256 else "hann"
    spec = compute_rfft_spectrum(x, sr, window=win, remove_dc=True)
    nyq = sr * 0.5
    b_lo = max(20.0, spec.df_hz * 4.0)
    b_hi = min(20000.0, nyq * 0.96)
    if expected_freq_hz is not None and expected_freq_hz > 0:
        span = max(expected_freq_hz * 0.08, 25.0)
        mask = (spec.freqs >= max(b_lo, expected_freq_hz - span)) & (spec.freqs <= min(b_hi, expected_freq_hz + span))
    else:
        mask = (spec.freqs >= b_lo) & (spec.freqs <= b_hi)
    idxs = np.flatnonzero(mask)
    if idxs.size == 0:
        return None
    pk_bin = int(idxs[int(np.argmax(spec.power_rms[idxs]))])
    f_est, _, _ = interpolate_peak(spec.freqs, spec.mag_linear, pk_bin, log_interp=True)
    # Verify tonal purity (peak power carries significant fraction of window RMS^2)
    hw = spec.window.main_lobe_half_width
    lo_b = max(1, pk_bin - hw)
    hi_b = min(spec.power_rms.shape[0] - 1, pk_bin + hw)
    tone_pow = float(np.sum(spec.power_rms[lo_b : hi_b + 1]))
    if tone_pow < 0.15 * (rms * rms):
        return None
    return float(f_est)


def _fit_phase_at_reference_time(
    x: np.ndarray,
    t_rel_s: np.ndarray,
    freq_hz: float,
) -> tuple[float, float]:
    """Least-squares fit x(t) ≈ A * cos(2*pi*f*t_rel + phi) + c. Returns (amp, phi_rad)."""
    w = 2.0 * np.pi * freq_hz * t_rel_s
    design = np.column_stack([np.cos(w), -np.sin(w), np.ones_like(w)])
    coeffs, _, _, _ = np.linalg.lstsq(design, x, rcond=None)
    a_cos, a_sin = float(coeffs[0]), float(coeffs[1])
    amp = float(np.hypot(a_cos, a_sin))
    phi = float(np.arctan2(a_sin, a_cos))
    return amp, phi


def _longest_zero_run(x: np.ndarray, zero_eps: float = 1e-6) -> int:
    zmask = np.abs(x) < zero_eps
    if not np.any(zmask):
        return 0
    pad = np.concatenate(([False], zmask, [False]))
    edges = np.diff(pad.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int(np.max(ends - starts)) if starts.size > 0 else 0


def _auto_detect_transitions(mono: np.ndarray, sr: float, max_count: int = 16) -> list[float]:
    """Fallback auto-detector for live transition timestamps when user omits transition_timestamps_s."""
    n = mono.shape[0]
    if n < 256:
        return []
    candidates: list[tuple[float, float]] = []

    # 1. Second-difference impulse peaks
    d2 = np.abs(np.diff(mono, n=2))
    med_d2 = float(np.median(d2))
    thr_d2 = max(med_d2 * 1.4826 * 15.0, 0.015)
    hits = np.flatnonzero(d2 > thr_d2)
    cool = max(1, int(round(sr * 0.08)))
    if hits.size > 0:
        splits = np.flatnonzero(np.diff(hits) > cool) + 1
        for cl in np.split(hits, splits):
            best = int(cl[int(np.argmax(d2[cl]))])
            candidates.append(((best + 1) / sr, float(d2[best])))

    # 2. 10 ms RMS step changes >= 3 dB
    blk = max(32, int(round(sr * 0.010)))
    n_blk = n // blk
    if n_blk >= 6:
        rms_b = np.sqrt(np.mean(mono[: n_blk * blk].reshape(n_blk, blk) ** 2, axis=1))
        rms_db = 20.0 * np.log10(np.maximum(rms_b, 1e-12))
        diff_db = np.abs(np.diff(rms_db))
        step_hits = np.flatnonzero(diff_db >= 3.0)
        for sh in step_hits:
            ts = ((sh + 1) * blk) / sr
            if all(abs(ts - c[0]) > 0.08 for c in candidates):
                candidates.append((ts, float(diff_db[sh]) * 0.01))

    candidates.sort(key=lambda item: item[1], reverse=True)
    selected = sorted(c[0] for c in candidates[:max_count])
    return [round(t, 4) for t in selected]


def analyze_live_transitions_signal(
    signal: np.ndarray,
    sample_rate: float,
    transition_timestamps_s: list[float] | None = None,
    window_pre_ms: float = 150.0,
    window_post_ms: float = 150.0,
    transient_half_window_ms: float = 25.0,
    expected_freq_hz: float | None = 997.0,
    calibration_offset_db: float = 0.0,
) -> dict[str, Any]:
    """Diagnose live DSP toggles / track transitions around `transition_timestamps_s`."""
    arr = ensure_2d(signal)
    sr = float(sample_rate)
    demodulated = False

    if is_1bit_bipolar_dsd(arr, sr):
        arr, demod_sr = demodulate_dsd_to_pcm(arr, int(round(sr)), cutoff_hz=35000.0)
        sr = float(demod_sr)
        demodulated = True

    n_samples, n_channels = arr.shape
    duration_s = n_samples / sr
    mono = np.mean(arr, axis=1)

    if transition_timestamps_s is None or len(transition_timestamps_s) == 0:
        ts_list = _auto_detect_transitions(mono, sr)
        auto_detected = True
    else:
        ts_list = sorted(float(t) for t in transition_timestamps_s if 0.0 < float(t) < duration_s)[:32]
        auto_detected = False

    # Precompute HF high-pass signal (> min(8 kHz, 0.4 * sr)) for hf_click_energy_dbfs
    hf_cut = min(8000.0, sr * 0.38)
    if expected_freq_hz is not None and expected_freq_hz >= 4000.0:
        hf_cut = min(max(expected_freq_hz * 1.8, 12000.0), sr * 0.42)
    if n_samples > 64 and hf_cut < sr * 0.48:
        sos_hf = butter(4, hf_cut, btype="high", fs=sr, output="sos")
        hf_sig = sosfiltfilt(sos_hf, arr, axis=0)
    else:
        hf_sig = np.zeros_like(arr)

    pre_n = max(64, int(round(sr * window_pre_ms / 1000.0)))
    post_n = max(64, int(round(sr * window_post_ms / 1000.0)))
    trans_n = max(16, int(round(sr * transient_half_window_ms / 1000.0)))
    slew_blk = max(8, int(round(sr * 0.001)))  # 1 ms RMS envelope for slew rate

    transitions_out: list[dict[str, Any]] = []
    anomalies: list[Anomaly] = []

    for idx_t, t_k in enumerate(ts_list):
        c_idx = int(round(t_k * sr))
        pre_i0 = max(0, c_idx - pre_n)
        pre_i1 = max(pre_i0 + 32, min(n_samples, c_idx - trans_n))
        post_i0 = min(n_samples - 32, max(0, c_idx + trans_n))
        post_i1 = min(n_samples, c_idx + post_n)
        tr_i0 = max(0, c_idx - trans_n)
        tr_i1 = min(n_samples, c_idx + trans_n)

        if pre_i1 <= pre_i0 + 16 or post_i1 <= post_i0 + 16 or tr_i1 <= tr_i0 + 8:
            continue

        # Aggregate worst-case metrics across channels (with ch0 reference for signed steps)
        ch_results: list[dict[str, Any]] = []
        for ch in range(n_channels):
            x_pre = arr[pre_i0:pre_i1, ch]
            x_post = arr[post_i0:post_i1, ch]
            x_tr = arr[tr_i0:tr_i1, ch]
            hf_pre = hf_sig[pre_i0:pre_i1, ch]
            hf_tr = hf_sig[tr_i0:tr_i1, ch]

            pre_rms = float(np.sqrt(np.mean(x_pre * x_pre)))
            post_rms = float(np.sqrt(np.mean(x_post * x_post)))
            pre_rms_db = linear_to_db(pre_rms) + calibration_offset_db
            post_rms_db = linear_to_db(post_rms) + calibration_offset_db
            gain_step_db = post_rms_db - pre_rms_db

            # Slew rate (dB / ms) inside t_k ± max(50 ms, transient_half_window_ms)
            sl_half = max(trans_n, int(round(sr * 0.050)))
            sl_seg = arr[max(0, c_idx - sl_half) : min(n_samples, c_idx + sl_half), ch]
            n_sl = sl_seg.shape[0] // slew_blk
            if n_sl >= 3:
                sl_rms = np.sqrt(np.mean(sl_seg[: n_sl * slew_blk].reshape(n_sl, slew_blk) ** 2, axis=1))
                sl_db = 20.0 * np.log10(np.maximum(sl_rms, 1e-12))
                dt_ms = (slew_blk / sr) * 1000.0
                slew_rate = float(np.max(np.abs(np.diff(sl_db))) / max(dt_ms, 1e-6))
            else:
                slew_rate = 0.0

            # Strict t_k ± 25 ms transient metrics
            zero_drop = _longest_zero_run(x_tr) if max(pre_rms, post_rms) > 3e-4 else 0
            dc_step = float(np.mean(x_post) - np.mean(x_pre))
            d2_tr = np.abs(np.diff(x_tr, n=2))
            d2_pre = np.abs(np.diff(x_pre, n=2))
            peak_d2 = float(np.max(d2_tr)) if d2_tr.size > 0 else 0.0
            pre_d2_p99 = float(np.percentile(d2_pre, 99.0)) if d2_pre.size > 0 else 1e-9
            d2_ratio = peak_d2 / max(pre_d2_p99, 1e-9)

            hf_tr_db = linear_to_db(float(np.sqrt(np.mean(hf_tr * hf_tr)))) + calibration_offset_db
            hf_pre_db = linear_to_db(float(np.sqrt(np.mean(hf_pre * hf_pre)))) + calibration_offset_db
            hf_excess_db = hf_tr_db - hf_pre_db

            # Carrier phase jump & group delay jump estimation
            f_car = _estimate_carrier_freq(x_pre, sr, expected_freq_hz=expected_freq_hz)
            phase_jump_deg: float | None = None
            gd_jump_samples: float | None = None
            if f_car is not None and post_rms > 1e-5:
                t_pre = (np.arange(pre_i0, pre_i1, dtype=np.float64) - float(c_idx)) / sr
                t_post = (np.arange(post_i0, post_i1, dtype=np.float64) - float(c_idx)) / sr
                amp_pre, phi_pre = _fit_phase_at_reference_time(x_pre, t_pre, f_car)
                amp_post, phi_post = _fit_phase_at_reference_time(x_post, t_post, f_car)
                if amp_pre > 1e-5 and amp_post > 1e-5:
                    dphi = float((phi_post - phi_pre + np.pi) % (2.0 * np.pi) - np.pi)
                    phase_jump_deg = float(np.degrees(dphi))
                    gd_jump_samples = float(-dphi * sr / (2.0 * np.pi * f_car))

            ch_results.append(
                {
                    "channel": ch,
                    "pre_rms_dbfs": pre_rms_db,
                    "post_rms_dbfs": post_rms_db,
                    "gain_step_db": gain_step_db,
                    "slew_rate_db_per_ms": slew_rate,
                    "carrier_freq_hz": f_car,
                    "phase_jump_deg": phase_jump_deg,
                    "group_delay_jump_samples": gd_jump_samples,
                    "zero_dropout_samples": zero_drop,
                    "dc_step_linear": dc_step,
                    "peak_abs_d2": peak_d2,
                    "d2_ratio_vs_pre": d2_ratio,
                    "hf_click_energy_dbfs": hf_tr_db,
                    "hf_click_excess_db": hf_excess_db,
                }
            )

        # Pick worst-case across channels for summary entry
        worst_d2 = max(ch_results, key=lambda c: c["peak_abs_d2"])
        worst_drop = max(ch_results, key=lambda c: c["zero_dropout_samples"])
        worst_dc = max(ch_results, key=lambda c: abs(c["dc_step_linear"]))
        worst_hf = max(ch_results, key=lambda c: c["hf_click_excess_db"])
        phase_valid = [c for c in ch_results if c["phase_jump_deg"] is not None]
        worst_ph = max(phase_valid, key=lambda c: abs(c["phase_jump_deg"])) if phase_valid else ch_results[0]
        c0 = ch_results[0]

        tr_flags: list[str] = []
        if worst_ph["phase_jump_deg"] is not None and abs(worst_ph["phase_jump_deg"]) > 2.0:
            tr_flags.append("phase_jump")
            anomalies.append(
                Anomaly(
                    kind="transition_phase_jump",
                    severity="critical" if abs(worst_ph["phase_jump_deg"]) > 10.0 else "warn",
                    timestamp_s=round(t_k, 5),
                    channel=int(worst_ph["channel"]),
                    details=(
                        f"Transition #{idx_t} at {t_k:.4f}s: carrier phase jump "
                        f"{worst_ph['phase_jump_deg']:+.2f}° "
                        f"(group delay jump ≈ {worst_ph['group_delay_jump_samples']:+.2f} samples)"
                    ),
                )
            )
        if worst_drop["zero_dropout_samples"] >= 4:
            tr_flags.append("zero_dropout")
            anomalies.append(
                Anomaly(
                    kind="transition_dropout",
                    severity="critical",
                    timestamp_s=round(t_k, 5),
                    channel=int(worst_drop["channel"]),
                    details=(
                        f"Transition #{idx_t} at {t_k:.4f}s: {worst_drop['zero_dropout_samples']} "
                        f"contiguous zero samples inside ±{transient_half_window_ms:.0f} ms"
                    ),
                )
            )
        if worst_d2["peak_abs_d2"] > 0.015 and worst_d2["d2_ratio_vs_pre"] > 6.0:
            tr_flags.append("click")
            anomalies.append(
                Anomaly(
                    kind="transition_click",
                    severity="critical" if worst_d2["peak_abs_d2"] > 0.05 else "warn",
                    timestamp_s=round(t_k, 5),
                    level_db=round(linear_to_db(worst_d2["peak_abs_d2"]), 2),
                    channel=int(worst_d2["channel"]),
                    details=(
                        f"Transition #{idx_t} at {t_k:.4f}s: click spike |d2|={worst_d2['peak_abs_d2']:.5f} "
                        f"({worst_d2['d2_ratio_vs_pre']:.1f}× pre-baseline)"
                    ),
                )
            )
        if abs(worst_dc["dc_step_linear"]) > 0.01:
            tr_flags.append("dc_step")
            anomalies.append(
                Anomaly(
                    kind="transition_dc_step",
                    severity="critical" if abs(worst_dc["dc_step_linear"]) > 0.05 else "warn",
                    timestamp_s=round(t_k, 5),
                    level_db=round(linear_to_db(abs(worst_dc["dc_step_linear"])), 2),
                    channel=int(worst_dc["channel"]),
                    details=f"Transition #{idx_t} at {t_k:.4f}s: DC step {worst_dc['dc_step_linear']:+.5f}",
                )
            )
        if worst_hf["hf_click_excess_db"] > 15.0 and worst_hf["hf_click_energy_dbfs"] > -85.0:
            tr_flags.append("hf_click_burst")
            anomalies.append(
                Anomaly(
                    kind="transition_hf_click",
                    severity="critical" if worst_hf["hf_click_energy_dbfs"] > -55.0 else "warn",
                    timestamp_s=round(t_k, 5),
                    level_db=round(worst_hf["hf_click_energy_dbfs"], 2),
                    channel=int(worst_hf["channel"]),
                    details=(
                        f"Transition #{idx_t} at {t_k:.4f}s: HF click energy "
                        f"{worst_hf['hf_click_energy_dbfs']:.1f} dBFS (+{worst_hf['hf_click_excess_db']:.1f} dB)"
                    ),
                )
            )

        transitions_out.append(
            {
                "index": idx_t,
                "timestamp_s": round(t_k, 5),
                "pre_rms_dbfs": round(c0["pre_rms_dbfs"], 2),
                "post_rms_dbfs": round(c0["post_rms_dbfs"], 2),
                "gain_step_db": round(c0["gain_step_db"], 2),
                "slew_rate_db_per_ms": round(max(c["slew_rate_db_per_ms"] for c in ch_results), 3),
                "carrier_freq_hz": round(worst_ph["carrier_freq_hz"], 2) if worst_ph["carrier_freq_hz"] else None,
                "phase_jump_deg": round(worst_ph["phase_jump_deg"], 3) if worst_ph["phase_jump_deg"] is not None else None,
                "group_delay_jump_samples": (
                    round(worst_ph["group_delay_jump_samples"], 3)
                    if worst_ph["group_delay_jump_samples"] is not None
                    else None
                ),
                "zero_dropout_samples": int(worst_drop["zero_dropout_samples"]),
                "dc_step_linear": round(worst_dc["dc_step_linear"], 6),
                "peak_abs_d2": round(worst_d2["peak_abs_d2"], 6),
                "d2_ratio_vs_pre": round(worst_d2["d2_ratio_vs_pre"], 2),
                "hf_click_energy_dbfs": round(worst_hf["hf_click_energy_dbfs"], 2),
                "hf_click_excess_db": round(worst_hf["hf_click_excess_db"], 2),
                "flags": tr_flags,
                "clean": len(tr_flags) == 0,
            }
        )

    # Per-interval steady-state SINAD / THD across [0, t_0], [t_0, t_1], ..., [t_{K-1}, duration_s]
    edges_s = [0.0, *ts_list, duration_s]
    guard_s = transient_half_window_ms / 1000.0
    intervals_out: list[dict[str, Any]] = []
    for iv_i in range(len(edges_s) - 1):
        t0 = edges_s[iv_i] + (guard_s if iv_i > 0 else 0.0)
        t1 = edges_s[iv_i + 1] - (guard_s if iv_i < len(edges_s) - 2 else 0.0)
        if t1 - t0 < 0.03:
            continue
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(n_samples, int(round(t1 * sr)))
        seg = mono[s0:s1]
        seg_rms_db = round(linear_to_db(float(np.sqrt(np.mean(seg * seg)))) + calibration_offset_db, 2)
        f_hz, lvl_db, l_thd, l_sinad = _quick_slice_sinad_thd(
            seg,
            sample_rate=sr,
            expected_freq_hz=expected_freq_hz,
            calibration_offset_db=calibration_offset_db,
        )
        intervals_out.append(
            {
                "interval_index": iv_i,
                "t_start_s": round(edges_s[iv_i], 4),
                "t_end_s": round(edges_s[iv_i + 1], 4),
                "rms_dbfs": seg_rms_db,
                "fundamental_hz": f_hz,
                "fundamental_dbfs": lvl_db,
                "local_thd_db": l_thd,
                "local_sinad_db": l_sinad,
            }
        )

    if len(intervals_out) >= 2:
        active_ivs = [iv for iv in intervals_out if iv["rms_dbfs"] > -75.0]
        if len(active_ivs) >= 2:
            best_sinad = max(iv["local_sinad_db"] for iv in active_ivs)
            for iv in active_ivs:
                drop = best_sinad - iv["local_sinad_db"]
                if drop >= 15.0:
                    anomalies.append(
                        Anomaly(
                            kind="interval_sinad_degradation",
                            severity="critical" if drop >= 25.0 else "warn",
                            timestamp_s=iv["t_start_s"],
                            level_db=iv["local_sinad_db"],
                            details=(
                                f"Interval #{iv['interval_index']} [{iv['t_start_s']:.3f}–{iv['t_end_s']:.3f}s]: "
                                f"local SINAD={iv['local_sinad_db']:.2f} dB (dropped -{drop:.1f} dB vs best {best_sinad:.2f} dB)"
                            ),
                        )
                    )

    clean_count = sum(1 for tr in transitions_out if tr["clean"])
    return {
        "metrics": {
            "duration_s": round(duration_s, 4),
            "sample_rate": int(round(sr)),
            "demodulated_dsd": demodulated,
            "auto_detected_timestamps": auto_detected,
            "transition_count": len(transitions_out),
            "clean_transition_count": clean_count,
            "all_transitions_clean": clean_count == len(transitions_out) and len(anomalies) == 0,
            "transitions": transitions_out,
            "intervals": intervals_out,
        },
        "anomalies": anomalies[:32],
    }
