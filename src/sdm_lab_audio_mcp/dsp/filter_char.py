"""Digital filter & oversampler characterization (`measure_oversampler_filter`).

Measures the complete digital filter passport from an impulse response, bandlimited noise, or sweep:
- `group_delay_samples`, `group_delay_ms`, `group_delay_std_ms`, `phase_type` ('Linear-Phase' / 'Minimum-Phase' / 'Intermediate-Phase')
- `pre_ringing_energy_ratio_db` & `pre_ringing_duration_ms`
- `passband_ripple_pp_db` (20 Hz - 20 kHz), `transition_band_3db_hz`, `nyquist_attenuation_db` (@ Fs_in/2),
  and `stopband_worst_image_db` (Fs_in/2 .. Fs_out/2).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import rfft as sp_rfft
from scipy.fft import rfftfreq as sp_rfftfreq
from scipy.signal import welch

from sdm_lab_audio_mcp.audio.dsd import demodulate_dsd_to_pcm, is_1bit_bipolar_dsd
from sdm_lab_audio_mcp.dsp.freq_response import _deconvolve_sweep_channel
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d, make_window
from sdm_lab_audio_mcp.models import Anomaly


def _detect_stimulus_mode(x: np.ndarray) -> str:
    """Auto-detect whether `x` is an impulse response (high crest factor > 22 dB) or noise/broadband."""
    rms = float(np.sqrt(np.mean(x * x)))
    pk = float(np.max(np.abs(x)))
    if rms <= 1e-15 or pk <= 1e-15:
        return "impulse"
    crest_db = 20.0 * np.log10(pk / rms)
    return "impulse" if crest_db >= 20.0 else "bandlimited_noise"


def characterize_oversampler_filter(
    signal: np.ndarray,
    sample_rate: int,
    input_sample_rate: int | None = None,
    mode: str = "auto",
    reference_signal: np.ndarray | None = None,
    reference_sample_rate: int | None = None,
    impulse_input_timestamp_s: float | None = None,
    passband_hz: tuple[float, float] = (20.0, 20000.0),
    stopband_start_hz: float | None = None,
) -> dict[str, Any]:
    """Compute digital filter passport (Linear/Min-Phase, pre-ringing, group delay, ripple, & stopband)."""
    arr = ensure_2d(signal)
    sr_out = int(sample_rate)
    if is_1bit_bipolar_dsd(arr, sr_out):
        arr, sr_out = demodulate_dsd_to_pcm(arr, sr_out, cutoff_hz=min(120000.0, sr_out * 0.05))

    x = arr[:, 0]  # Primary channel (ch0)
    sr_in = int(input_sample_rate or reference_sample_rate or (44100 if sr_out % 44100 == 0 else 48000))
    if sr_in > sr_out:
        sr_in = sr_out
    nyq_in = sr_in * 0.5
    nyq_out = sr_out * 0.5

    m_norm = mode.lower().strip()
    if m_norm == "auto":
        if reference_signal is not None:
            m_norm = "sweep"
        else:
            m_norm = _detect_stimulus_mode(x)

    if m_norm not in ("impulse", "bandlimited_noise", "sweep"):
        raise ValueError(f"Unsupported mode '{mode}'. Use 'auto', 'impulse', 'bandlimited_noise', or 'sweep'.")

    anomalies: list[Anomaly] = []

    if m_norm == "bandlimited_noise":
        n = x.shape[0]
        nperseg = min(65536, max(1024, 1 << int(np.floor(np.log2(max(n // 4, 1024))))))
        w, _ = make_window("bh7", nperseg)
        freqs, pxx = welch(
            x - float(np.mean(x)),
            fs=float(sr_out),
            window=w,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            scaling="density",
            detrend=False,
        )
        mag_db = 10.0 * np.log10(np.maximum(pxx, 1e-30))
        ref_mask = (freqs >= 100.0) & (freqs <= min(10000.0, nyq_in * 0.5))
        ref_db = float(np.median(mag_db[ref_mask])) if np.any(ref_mask) else float(np.max(mag_db))
        rel_db = mag_db - ref_db

        pb_lo = max(passband_hz[0], 20.0)
        pb_hi = min(passband_hz[1], nyq_in * 0.90)
        pb_mask = (freqs >= pb_lo) & (freqs <= pb_hi)
        pb_ripple_pp = round(float(np.max(rel_db[pb_mask]) - np.min(rel_db[pb_mask])), 3) if np.any(pb_mask) else 0.0

        above_1k = freqs >= 1000.0
        f_3db: float | None = None
        if np.any(above_1k):
            fa = freqs[above_1k]
            ra = rel_db[above_1k]
            b3 = np.flatnonzero(ra <= -3.0)
            if b3.size > 0:
                f_3db = round(float(fa[int(b3[0])]), 2)

        nyq_atten = round(float(np.interp(nyq_in, freqs, rel_db)), 2) if nyq_in < nyq_out else None

        sb_lo = float(stopband_start_hz) if stopband_start_hz is not None else min(nyq_in * 1.10, nyq_out * 0.95)
        sb_hi = nyq_out * 0.98
        sb_mask = (freqs >= sb_lo) & (freqs <= sb_hi)
        if np.any(sb_mask):
            sb_worst = round(float(np.max(rel_db[sb_mask])), 2)
            sb_worst_hz = round(float(freqs[sb_mask][int(np.argmax(rel_db[sb_mask]))]), 1)
        else:
            sb_worst = None
            sb_worst_hz = None

        return {
            "metrics": {
                "mode_used": "bandlimited_noise",
                "sample_rate_in": sr_in,
                "sample_rate_out": sr_out,
                "oversampling_ratio": round(sr_out / float(sr_in), 3),
                "group_delay_samples": None,
                "group_delay_ms": None,
                "group_delay_std_ms": None,
                "phase_type": "unknown_noise_only",
                "pre_ringing_energy_ratio_db": None,
                "pre_ringing_duration_ms": None,
                "passband_ripple_pp_db": pb_ripple_pp,
                "transition_band_3db_hz": f_3db,
                "nyquist_attenuation_db": nyq_atten,
                "stopband_range_hz": [round(sb_lo, 1), round(sb_hi, 1)] if sb_worst is not None else None,
                "stopband_worst_image_db": sb_worst,
                "stopband_worst_image_hz": sb_worst_hz,
            },
            "anomalies": anomalies,
        }

    # Impulse or Sweep-deconvolved IR analysis
    if m_norm == "sweep":
        if reference_signal is None:
            raise ValueError("mode='sweep' requires reference_signal.")
        ref_arr = ensure_2d(reference_signal)[:, 0]
        sr_ref = int(reference_sample_rate or sr_in)
        f_end_sw = min(sr_ref, sr_out) * 0.47
        _, _, _, ir_extracted, _ = _deconvolve_sweep_channel(
            x,
            ref_arr,
            sample_rate_dut=sr_out,
            sample_rate_ref=sr_ref,
            f_start_hz=20.0,
            f_end_hz=f_end_sw,
        )
        h = ir_extracted
        sr_ir = min(sr_out, sr_ref)
        ref_t0_s: float | None = None
    else:
        h = x - float(np.median(x[: min(64, x.shape[0])])) if x.shape[0] > 64 else x
        sr_ir = sr_out
        ref_t0_s = impulse_input_timestamp_s

    n_h = h.shape[0]
    peak_idx = int(np.argmax(np.abs(h)))
    peak_val = float(np.abs(h[peak_idx]))
    if peak_val <= 1e-15:
        raise ValueError("Impulse response is silent (zero peak).")

    # Window around IR peak (up to ±200 ms, capped at 524288 samples)
    half_cap = min(262144, max(256, int(round(sr_ir * 0.200))))
    i0 = max(0, peak_idx - half_cap)
    i1 = min(n_h, peak_idx + half_cap)
    h_seg = h[i0:i1]
    p_rel = peak_idx - i0

    # Identify main-lobe rise/fall boundaries (first zero-crossing or causal zero onset on each side of peak)
    # so the monotonic leading edge of a bandlimited Minimum-Phase pulse is never miscounted as pre-ringing.
    pk_sign = 1.0 if h_seg[p_rel] >= 0.0 else -1.0
    p_lobe_start = p_rel
    while p_lobe_start > 0:
        prev_v = h_seg[p_lobe_start - 1] * pk_sign
        cur_v = h_seg[p_lobe_start] * pk_sign
        if prev_v <= 0.0:
            break
        if prev_v > cur_v and cur_v < 0.25 * peak_val:
            break
        p_lobe_start -= 1

    p_lobe_end = p_rel
    while p_lobe_end < h_seg.shape[0] - 1:
        nxt_v = h_seg[p_lobe_end + 1] * pk_sign
        cur_v = h_seg[p_lobe_end] * pk_sign
        if nxt_v <= 0.0:
            break
        if nxt_v > cur_v and cur_v < 0.25 * peak_val:
            break
        p_lobe_end += 1

    # Pre-ringing vs Post-ringing sidelobe energy & duration (-80 dB threshold)
    pre_part = h_seg[:p_lobe_start]
    post_part = h_seg[p_lobe_end + 1 :]
    e_pre = float(np.sum(pre_part * pre_part))
    e_post = float(np.sum(post_part * post_part))
    if e_pre <= 1e-30:
        pre_ratio_db = -240.0
    else:
        pre_ratio_db = float(max(-240.0, 10.0 * np.log10(e_pre / max(e_post, 1e-30))))

    ring_thr = peak_val * 1e-4  # -80 dB relative to impulse peak
    pre_hits = np.flatnonzero(np.abs(pre_part) >= ring_thr)
    if pre_hits.size > 0:
        pre_dur_samples = int(p_lobe_start - int(pre_hits[0]))
        pre_dur_ms = 1000.0 * pre_dur_samples / float(sr_ir)
    else:
        pre_dur_samples = 0
        pre_dur_ms = 0.0

    # Effective causal filter group delay from either known input impulse timestamp OR filter onset
    if ref_t0_s is not None:
        base_delay_samples = float(peak_idx) - ref_t0_s * float(sr_ir)
    else:
        all_hits = np.flatnonzero(np.abs(h_seg) >= peak_val * 1e-6)
        onset_rel = int(all_hits[0]) if all_hits.size > 0 else p_rel
        base_delay_samples = float(p_rel - onset_rel)

    # High-resolution FFT of IR segment
    n_fft = max(65536, 1 << int(np.ceil(np.log2(max(h_seg.shape[0] * 2, 1024)))))
    H = sp_rfft(h_seg, n=n_fft)
    freqs = sp_rfftfreq(n_fft, d=1.0 / float(sr_ir))
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-15))

    ref_mask = (freqs >= 100.0) & (freqs <= min(5000.0, nyq_in * 0.5))
    ref_db = float(np.median(mag_db[ref_mask])) if np.any(ref_mask) else float(np.max(mag_db))
    rel_db = mag_db - ref_db

    # Residual phase around p_rel -> passband group delay & variance
    H_centered = H * np.exp(1j * 2.0 * np.pi * freqs * (p_rel / float(sr_ir)))
    phase_unw = np.unwrap(np.angle(H_centered))
    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
    gd_res_samples = -np.gradient(phase_unw, df) * (float(sr_ir) / (2.0 * np.pi))
    gd_total_samples = base_delay_samples + gd_res_samples
    gd_total_ms = 1000.0 * gd_total_samples / float(sr_ir)

    pb_lo = max(passband_hz[0], 20.0)
    pb_hi = min(passband_hz[1], nyq_in * 0.90)
    pb_mask = (freqs >= pb_lo) & (freqs <= pb_hi)
    if np.any(pb_mask):
        pb_vals = rel_db[pb_mask]
        pb_ripple_pp = round(float(np.max(pb_vals) - np.min(pb_vals)), 4)
        gd_pb_ms = gd_total_ms[pb_mask]
        gd_pb_samp = gd_total_samples[pb_mask]
        gd_ms_med = round(float(np.median(gd_pb_ms)), 4)
        gd_samp_med = round(float(np.median(gd_pb_samp)), 2)
        gd_std_ms = round(float(np.std(gd_pb_ms)), 4)
        gd_pp_ms = round(float(np.max(gd_pb_ms) - np.min(gd_pb_ms)), 4)
    else:
        pb_ripple_pp = 0.0
        gd_ms_med = round(1000.0 * base_delay_samples / float(sr_ir), 4)
        gd_samp_med = round(base_delay_samples, 2)
        gd_std_ms = 0.0
        gd_pp_ms = 0.0

    # Classify phase type (Linear-Phase vs Minimum-Phase vs Intermediate-Phase)
    if abs(pre_ratio_db) <= 1.5 and gd_std_ms < 0.05:
        phase_type = "Linear-Phase"
    elif pre_ratio_db <= -40.0:
        phase_type = "Minimum-Phase"
    else:
        phase_type = "Intermediate-Phase"

    # Transition -3 dB frequency & Nyquist attenuation (@ Fs_in / 2)
    above_1k = freqs >= 1000.0
    f_3db: float | None = None
    if np.any(above_1k):
        fa = freqs[above_1k]
        ra = rel_db[above_1k]
        b3 = np.flatnonzero(ra <= -3.0)
        if b3.size > 0:
            f_3db = round(float(fa[int(b3[0])]), 2)

    nyq_ir = sr_ir * 0.5
    nyq_atten = round(float(np.interp(nyq_in, freqs, rel_db)), 2) if nyq_in <= nyq_ir * 0.999 else None

    # Stopband worst image rejection [stopband_start_hz .. nyq_ir * 0.98]
    if stopband_start_hz is not None:
        sb_lo = float(stopband_start_hz)
    elif nyq_ir > nyq_in * 1.15:
        sb_lo = nyq_in * 1.10
    else:
        sb_lo = (f_3db * 1.25) if (f_3db is not None and f_3db * 1.25 < nyq_ir * 0.95) else (nyq_ir * 0.90)
    sb_hi = nyq_ir * 0.98
    sb_mask = (freqs >= sb_lo) & (freqs <= sb_hi)
    if np.any(sb_mask):
        sb_worst = round(float(np.max(rel_db[sb_mask])), 2)
        sb_worst_hz = round(float(freqs[sb_mask][int(np.argmax(rel_db[sb_mask]))]), 1)
    else:
        sb_worst = None
        sb_worst_hz = None

    if pb_ripple_pp > 0.5:
        anomalies.append(
            Anomaly(
                kind="filter_passband_ripple",
                severity="warn" if pb_ripple_pp <= 2.0 else "critical",
                level_db=pb_ripple_pp,
                details=f"Elevated passband ripple ({pb_lo:.0f}-{pb_hi:.0f} Hz): {pb_ripple_pp:.3f} dB p-p",
            )
        )
    if sb_worst is not None and sb_worst > -60.0 and nyq_ir > nyq_in * 1.15:
        anomalies.append(
            Anomaly(
                kind="weak_stopband_rejection",
                severity="warn" if sb_worst <= -30.0 else "critical",
                frequency_hz=sb_worst_hz,
                level_db=sb_worst,
                details=f"Stopband image leakage: worst lobe {sb_worst:.2f} dB at {sb_worst_hz:.1f} Hz",
            )
        )

    return {
        "metrics": {
            "mode_used": m_norm,
            "sample_rate_in": sr_in,
            "sample_rate_out": sr_out,
            "oversampling_ratio": round(sr_out / float(sr_in), 3),
            "peak_sample_index": peak_idx,
            "group_delay_samples": gd_samp_med,
            "group_delay_ms": gd_ms_med,
            "group_delay_std_ms": gd_std_ms,
            "group_delay_pp_ms": gd_pp_ms,
            "phase_type": phase_type,
            "pre_ringing_energy_ratio_db": round(pre_ratio_db, 2),
            "pre_ringing_duration_ms": round(pre_dur_ms, 3),
            "pre_ringing_duration_samples": pre_dur_samples,
            "passband_ripple_pp_db": pb_ripple_pp,
            "transition_band_3db_hz": f_3db,
            "nyquist_attenuation_db": nyq_atten,
            "stopband_range_hz": [round(sb_lo, 1), round(sb_hi, 1)] if sb_worst is not None else None,
            "stopband_worst_image_db": sb_worst,
            "stopband_worst_image_hz": sb_worst_hz,
        },
        "anomalies": anomalies,
    }
