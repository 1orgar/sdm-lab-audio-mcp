"""Logarithmic sine-sweep frequency response measurement via Farina deconvolution.

Supports:
- Same-rate and cross-sample-rate transfer function measurement (e.g., 48 kHz Ref -> 768 kHz or DSD DUT)
- Linear IR gating (free of Farina harmonic distortion precursors) + group delay (ms / samples)
- Exact magnitude deviations at user checkpoints (e.g. 20/40/80/160 kHz)
- Analytical RBJ biquad (`expected_biquads`) & arbitrary `target_curve_hz_db` verification
"""

from __future__ import annotations

from math import gcd
from typing import Any

import numpy as np
from scipy.fft import irfft as sp_irfft
from scipy.fft import next_fast_len
from scipy.fft import rfft as sp_rfft
from scipy.fft import rfftfreq as sp_rfftfreq
from scipy.signal import resample_poly

from sdm_lab_audio_mcp.audio.dsd import demodulate_dsd_to_pcm, is_1bit_bipolar_dsd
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


def compute_rbj_biquad_coeffs(
    biquad: dict[str, Any],
    default_sample_rate: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute normalized RBJ Audio EQ Cookbook digital biquad coefficients (b, a, fs).

    Accepts dict keys:
    - `type`: 'peaking' | 'low_shelf' | 'high_shelf' | 'low_pass' | 'high_pass' | 'notch' | 'band_pass' | 'all_pass' | 'preamp'
    - `freq_hz` (or `fc`/`f0`), `gain_db` (or `preamp_db`), `q` (or `Q`), optional `slope`/`S`, optional `sample_rate`
    - OR explicit coefficients `b0, b1, b2, a0, a1, a2`.
    """
    fs = float(biquad.get("sample_rate") or default_sample_rate)
    if all(k in biquad for k in ("b0", "b1", "b2", "a0", "a1", "a2")):
        a0 = float(biquad["a0"])
        b = np.array([float(biquad["b0"]), float(biquad["b1"]), float(biquad["b2"])], dtype=np.float64) / a0
        a = np.array([1.0, float(biquad["a1"]) / a0, float(biquad["a2"]) / a0], dtype=np.float64)
        return b, a, fs

    btype = str(biquad.get("type", "peaking")).lower().strip().replace("-", "_")
    if btype in ("preamp", "gain"):
        g_db = float(biquad.get("gain_db", biquad.get("preamp_db", 0.0)))
        g_lin = 10.0 ** (g_db / 20.0)
        return np.array([g_lin, 0.0, 0.0], dtype=np.float64), np.array([1.0, 0.0, 0.0], dtype=np.float64), fs

    f0 = float(biquad.get("freq_hz", biquad.get("fc", biquad.get("f0", 1000.0))))
    gain_db = float(biquad.get("gain_db", 0.0))
    q = float(biquad.get("q", biquad.get("Q", 0.7071067811865476)))
    q = max(q, 1e-6)
    f0 = float(np.clip(f0, 1e-3, fs * 0.4999))

    w0 = 2.0 * np.pi * f0 / fs
    cos_w0 = float(np.cos(w0))
    sin_w0 = float(np.sin(w0))
    a_amp = 10.0 ** (gain_db / 40.0)

    if "slope" in biquad or "S" in biquad:
        slope = max(float(biquad.get("slope", biquad.get("S", 1.0))), 1e-6)
        alpha = (sin_w0 * 0.5) * float(np.sqrt(max((a_amp + 1.0 / a_amp) * (1.0 / slope - 1.0) + 2.0, 1e-12)))
    else:
        alpha = sin_w0 / (2.0 * q)

    if btype in ("peaking", "peak", "bell", "peaking_eq"):
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp
    elif btype in ("low_shelf", "lowshelf"):
        two_sa = 2.0 * float(np.sqrt(a_amp)) * alpha
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sa)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sa)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sa
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sa
    elif btype in ("high_shelf", "highshelf"):
        two_sa = 2.0 * float(np.sqrt(a_amp)) * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sa)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sa)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sa
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sa
    elif btype in ("low_pass", "lowpass", "lpf"):
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif btype in ("high_pass", "highpass", "hpf"):
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif btype == "notch":
        b0 = 1.0
        b1 = -2.0 * cos_w0
        b2 = 1.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif btype in ("band_pass", "bandpass", "bpf"):
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif btype in ("all_pass", "allpass", "apf"):
        b0 = 1.0 - alpha
        b1 = -2.0 * cos_w0
        b2 = 1.0 + alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    else:
        raise ValueError(f"Unsupported RBJ biquad type '{btype}'.")

    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a, fs


def evaluate_rbj_biquads_db(
    freqs_hz: np.ndarray,
    expected_biquads: list[dict[str, Any]],
    default_sample_rate: float,
) -> np.ndarray:
    """Evaluate exact combined analytical magnitude response (in dB) of a cascade of RBJ biquads."""
    total_db = np.zeros_like(freqs_hz, dtype=np.float64)
    for bq in expected_biquads:
        if "preamp_db" in bq and "type" not in bq and "freq_hz" not in bq and "fc" not in bq:
            total_db += float(bq["preamp_db"])
            continue
        b, a, fs = compute_rbj_biquad_coeffs(bq, default_sample_rate=default_sample_rate)
        z1 = np.exp(-1j * 2.0 * np.pi * freqs_hz / fs)
        z2 = z1 * z1
        num = b[0] + b[1] * z1 + b[2] * z2
        den = a[0] + a[1] * z1 + a[2] * z2
        h = num / np.where(np.abs(den) > 1e-18, den, 1e-18)
        total_db += 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))
    return total_db


def _evaluate_target_curve_db(
    freqs_hz: np.ndarray,
    expected_biquads: list[dict[str, Any]] | None,
    target_curve_hz_db: list[tuple[float, float]] | list[list[float]] | None,
    default_biquad_sr: float,
) -> np.ndarray | None:
    """Build combined analytical target curve in dB on `freqs_hz`."""
    target: np.ndarray | None = None
    if expected_biquads:
        target = evaluate_rbj_biquads_db(freqs_hz, expected_biquads, default_sample_rate=default_biquad_sr)
    if target_curve_hz_db:
        pts = sorted((float(p[0]), float(p[1])) for p in target_curve_hz_db)
        f_pts = np.log2(np.maximum(np.array([p[0] for p in pts], dtype=np.float64), 1e-3))
        db_pts = np.array([p[1] for p in pts], dtype=np.float64)
        interp_db = np.interp(
            np.log2(np.maximum(freqs_hz, 1e-3)),
            f_pts,
            db_pts,
            left=float(db_pts[0]),
            right=float(db_pts[-1]),
        )
        target = interp_db if target is None else (target + interp_db)
    return target


def _deconvolve_sweep_channel(
    meas: np.ndarray,
    ref: np.ndarray,
    sample_rate_dut: int,
    sample_rate_ref: int,
    f_start_hz: float,
    f_end_hz: float,
    ir_pre_ms: float = 40.0,
    ir_post_ms: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Farina regularized deconvolution supporting identical or cross sample rates (sr_ref != sr_dut).

    Returns (freqs, mag_db, group_delay_ms, ir_windowed, latency_ms).
    """
    sr_dut = int(sample_rate_dut)
    sr_ref = int(sample_rate_ref)
    sr_common = min(sr_dut, sr_ref)

    meas_z = meas - float(np.mean(meas))
    ref_z = ref - float(np.mean(ref))

    dur_meas = meas_z.shape[0] / float(sr_dut)
    dur_ref = ref_z.shape[0] / float(sr_ref)
    min_dur_s = dur_meas + dur_ref

    if sr_dut == sr_ref:
        n_fft_common = 1 << int(np.ceil(np.log2(max(meas_z.shape[0] + ref_z.shape[0], 2048))))
        Y_c = sp_rfft(meas_z, n=n_fft_common)
        X_c = sp_rfft(ref_z, n=n_fft_common)
        freqs_full = sp_rfftfreq(n_fft_common, d=1.0 / float(sr_common))
        amp_scale = 1.0
    else:
        g = gcd(sr_dut, sr_ref)
        p_dut = sr_dut // g
        q_ref = sr_ref // g
        if max(p_dut, q_ref) <= 2048:
            # Exact matching df = g / k across both sample rates with zero resampling loss!
            k_min = int(np.ceil(min_dur_s * g))
            k = int(next_fast_len(max(k_min, 64)))
            n_fft_dut = p_dut * k
            n_fft_ref = q_ref * k
            n_fft_common = min(n_fft_dut, n_fft_ref)
            Y_full = sp_rfft(meas_z, n=n_fft_dut)
            X_full = sp_rfft(ref_z, n=n_fft_ref)
            n_bins_common = n_fft_common // 2 + 1
            Y_c = Y_full[:n_bins_common]
            X_c = X_full[:n_bins_common]
            freqs_full = sp_rfftfreq(n_fft_common, d=1.0 / float(sr_common))
            # Continuous-time FFT scaling: Y_dut(f)/X_ref(f) = (sr_dut/sr_ref) * H(f)
            amp_scale = float(sr_ref) / float(sr_dut)
        else:
            # Fallback for non-standard coprime rates: high-precision polyphase alignment to sr_common
            if sr_dut > sr_ref:
                meas_al = resample_poly(meas_z, sr_ref, sr_dut, window=("kaiser", 14.0))
                ref_al = ref_z
            else:
                meas_al = meas_z
                ref_al = resample_poly(ref_z, sr_dut, sr_ref, window=("kaiser", 14.0))
            n_fft_common = 1 << int(np.ceil(np.log2(max(meas_al.shape[0] + ref_al.shape[0], 2048))))
            Y_c = sp_rfft(meas_al, n=n_fft_common)
            X_c = sp_rfft(ref_al, n=n_fft_common)
            freqs_full = sp_rfftfreq(n_fft_common, d=1.0 / float(sr_common))
            amp_scale = 1.0

    # Band-aware Tikhonov regularization
    x_pow = np.abs(X_c) ** 2
    in_sweep = (freqs_full >= f_start_hz * 0.9) & (freqs_full <= f_end_hz * 1.05)
    median_in = float(np.median(x_pow[in_sweep])) if np.any(in_sweep) else float(np.max(x_pow))
    reg = np.where(in_sweep, median_in * 1e-11, max(median_in * 1e-3, 1e-18))

    H_raw = ((Y_c * np.conj(X_c)) / (x_pow + reg)) * amp_scale
    ir = sp_irfft(H_raw, n=n_fft_common)

    # Locate the linear impulse response peak
    peak_idx = int(np.argmax(np.abs(ir)))
    lag_samples = peak_idx if peak_idx <= n_fft_common // 2 else (peak_idx - n_fft_common)
    latency_ms = 1000.0 * lag_samples / float(sr_common)

    # Window around linear IR peak to isolate linear H(f) from Farina harmonic precursors
    pre_n = max(16, int(round(sr_common * ir_pre_ms / 1000.0)))
    post_n = max(32, int(round(sr_common * ir_post_ms / 1000.0)))
    if f_end_hz > f_start_hz * 2.0:
        h2_sep_s = dur_ref * np.log(2.0) / np.log(f_end_hz / f_start_hz)
        pre_n = min(pre_n, max(16, int(round(0.45 * h2_sep_s * sr_common))))

    win_len = pre_n + post_n
    idxs = (np.arange(-pre_n, post_n) + peak_idx) % n_fft_common
    ir_seg = ir[idxs].copy()

    # Smooth Tukey-like fade on the outer edges of the IR gate
    fade_pre = max(4, pre_n // 5)
    fade_post = max(4, post_n // 5)
    ir_seg[:fade_pre] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_pre) / float(fade_pre)))
    ir_seg[-fade_post:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_post) / float(fade_post)))

    # High-resolution FFT of the clean linear impulse response
    n_ir_fft = max(32768, 1 << int(np.ceil(np.log2(max(win_len * 2, 1024)))))
    H_clean = sp_rfft(ir_seg, n=n_ir_fft)
    freqs = sp_rfftfreq(n_ir_fft, d=1.0 / float(sr_common))
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H_clean), 1e-12))

    # Group delay (ms): remove known integer gate offset `pre_n` before unwrapping phase
    t_gate_s = pre_n / float(sr_common)
    H_centered = H_clean * np.exp(1j * 2.0 * np.pi * freqs * t_gate_s)
    unwrapped_phase = np.unwrap(np.angle(H_centered))
    df_ir = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
    dphi_df = np.gradient(unwrapped_phase, df_ir)
    gd_res_ms = -1000.0 * dphi_df / (2.0 * np.pi)
    gd_total_ms = latency_ms + gd_res_ms

    return freqs, mag_db, gd_total_ms, ir_seg, latency_ms


def _eval_at_freq(freqs: np.ndarray, values: np.ndarray, target_hz: float, frac_bw: float = 0.015, power_avg: bool = True) -> float:
    """Evaluate magnitude (or group delay) at target_hz using narrow log-band averaging (±1.5%)."""
    lo = target_hz * (1.0 - frac_bw)
    hi = target_hz * (1.0 + frac_bw)
    mask = (freqs >= lo) & (freqs <= hi)
    if np.count_nonzero(mask) >= 2:
        if power_avg:
            lin_pow = 10.0 ** (values[mask] / 10.0)
            return float(10.0 * np.log10(max(float(np.mean(lin_pow)), 1e-24)))
        return float(np.median(values[mask]))
    return float(np.interp(target_hz, freqs, values))


def measure_log_sweep_response(
    measured_signal: np.ndarray,
    sample_rate: int,
    f_start_hz: float = 20.0,
    f_end_hz: float | None = None,
    sweep_duration_s: float | None = None,
    reference_signal: np.ndarray | None = None,
    reference_sample_rate: int | None = None,
    ref_freq_hz: float = 1000.0,
    checkpoints_hz: list[float] | None = None,
    passband_hz: tuple[float, float] = (20.0, 20000.0),
    passband_warn_db: float = 0.5,
    sweep_amplitude_dbfs: float = -3.0,
    sweep_fade_ms: float = 5.0,
    expected_biquads: list[dict[str, Any]] | None = None,
    target_curve_hz_db: list[tuple[float, float]] | list[list[float]] | None = None,
    biquad_sample_rate: int | None = None,
    evaluate_flatness: bool = True,
    target_tolerance_db: float = 0.25,
    align_target_gain: bool = False,
) -> dict[str, Any]:
    """Measure Frequency Response, Group Delay, & optional RBJ/target-curve error from a log sine sweep."""
    meas_arr = ensure_2d(measured_signal)
    sr_dut = int(sample_rate)
    sr_ref = int(reference_sample_rate) if reference_sample_rate is not None else sr_dut

    # Auto-demodulate 1-bit DSD DUT to high-rate PCM (352.8/384 kHz or 176.4/192 kHz) for clean H(f)
    demodulated_dut = False
    if is_1bit_bipolar_dsd(meas_arr, sr_dut):
        target_demod_sr = (
            352800
            if sr_dut % 352800 == 0
            else (384000 if sr_dut % 384000 == 0 else (176400 if sr_dut % 176400 == 0 else 192000))
        )
        demod_cut = min(target_demod_sr * 0.43, max(35000.0, (f_end_hz or 90000.0) * 1.15))
        meas_arr, sr_dut = demodulate_dsd_to_pcm(
            meas_arr,
            sample_rate_dsd=sr_dut,
            cutoff_hz=demod_cut,
            target_sr=target_demod_sr,
        )
        demodulated_dut = True

    common_nyquist = min(sr_dut, sr_ref) * 0.5
    eff_f_end = (
        float(f_end_hz)
        if f_end_hz is not None
        else min(common_nyquist * 0.94, 90000.0 if common_nyquist > 48000 else common_nyquist * 0.94)
    )
    if eff_f_end >= common_nyquist:
        eff_f_end = common_nyquist * 0.95
    if f_start_hz <= 0 or eff_f_end <= f_start_hz:
        raise ValueError(f"Invalid sweep range [{f_start_hz}, {eff_f_end}] Hz for sr_dut={sr_dut}, sr_ref={sr_ref}")

    if reference_signal is not None:
        ref_arr = ensure_2d(reference_signal)
    else:
        dur_s = float(sweep_duration_s) if sweep_duration_s is not None else (meas_arr.shape[0] / float(sr_dut))
        ref_arr = generate_log_sweep(
            duration_s=dur_s,
            sample_rate=sr_ref,
            f_start_hz=f_start_hz,
            f_end_hz=eff_f_end,
            amplitude_dbfs=sweep_amplitude_dbfs,
            channels=meas_arr.shape[1],
            fade_ms=sweep_fade_ms,
        )

    raw_cps = list(checkpoints_hz) if checkpoints_hz is not None else list(DEFAULT_FR_CHECKPOINTS_HZ)
    valid_cps = sorted(
        {float(f) for f in raw_cps if f_start_hz * 0.95 <= float(f) <= min(eff_f_end * 1.02, common_nyquist * 0.95)}
    )

    has_target = bool(expected_biquads) or bool(target_curve_hz_db)
    # If an intentional EQ/target curve is provided, disable flat-line passband failure by default
    check_flatness = evaluate_flatness and (not has_target)
    eff_biquad_sr = float(biquad_sample_rate or sr_ref)

    per_channel: list[dict[str, Any]] = []
    anomalies: list[Anomaly] = []
    plot_freqs: np.ndarray | None = None
    plot_rel_db: np.ndarray | None = None
    plot_ir: np.ndarray | None = None
    plot_target_db: np.ndarray | None = None

    for ch in range(meas_arr.shape[1]):
        ref_ch = ref_arr[:, min(ch, ref_arr.shape[1] - 1)]
        freqs, mag_db, gd_ms, ir_seg, latency_ms = _deconvolve_sweep_channel(
            meas_arr[:, ch],
            ref_ch,
            sample_rate_dut=sr_dut,
            sample_rate_ref=sr_ref,
            f_start_hz=f_start_hz,
            f_end_hz=eff_f_end,
        )
        ref_level = _eval_at_freq(freqs, mag_db, ref_freq_hz)
        rel_db = mag_db - ref_level

        target_abs_db = (
            _evaluate_target_curve_db(freqs, expected_biquads, target_curve_hz_db, default_biquad_sr=eff_biquad_sr)
            if has_target
            else None
        )

        # Passband range inside valid sweep region
        pb_lo = max(passband_hz[0], f_start_hz * 1.05)
        pb_hi = min(passband_hz[1], eff_f_end * 0.96, common_nyquist * 0.94)
        pb_mask = (freqs >= pb_lo) & (freqs <= pb_hi)

        # Target curve comparison (absolute transfer gain or mean-aligned if analog chain gain differs)
        max_target_err_db: float | None = None
        rms_target_err_db: float | None = None
        target_gain_offset_db: float | None = None
        target_err_curve: np.ndarray | None = None
        if target_abs_db is not None:
            if align_target_gain and np.any(pb_mask):
                offset = float(np.median(mag_db[pb_mask] - target_abs_db[pb_mask]))
                target_gain_offset_db = round(offset, 4)
                target_err_curve = (mag_db - offset) - target_abs_db
            else:
                target_gain_offset_db = 0.0
                target_err_curve = mag_db - target_abs_db

            if np.any(pb_mask):
                pb_err = target_err_curve[pb_mask]
                max_target_err_db = round(float(np.max(np.abs(pb_err))), 4)
                rms_target_err_db = round(float(np.sqrt(np.mean(pb_err * pb_err))), 4)
                if max_target_err_db > target_tolerance_db:
                    anomalies.append(
                        Anomaly(
                            kind="target_response_deviation",
                            severity="critical" if max_target_err_db > max(1.0, target_tolerance_db * 4.0) else "warn",
                            level_db=max_target_err_db,
                            channel=ch,
                            details=(
                                f"Target EQ/curve error on ch{ch} ({pb_lo:.0f}–{pb_hi:.0f} Hz): "
                                f"max |H - H_target| = {max_target_err_db:.4f} dB "
                                f"(RMS={rms_target_err_db:.4f} dB, limit={target_tolerance_db:.3f} dB)"
                            ),
                        )
                    )

        if ch == 0:
            plot_freqs = freqs
            plot_rel_db = mag_db if has_target else rel_db
            plot_ir = ir_seg
            plot_target_db = target_abs_db

        cp_list: list[dict[str, float]] = []
        cp_map: dict[str, float] = {}
        for fc in valid_cps:
            dev = round(_eval_at_freq(freqs, rel_db, fc), 3)
            cp_entry: dict[str, float] = {"freq_hz": fc, "deviation_db": dev}
            if target_abs_db is not None and target_err_curve is not None:
                meas_abs = round(_eval_at_freq(freqs, mag_db, fc), 3)
                tgt_val = round(_eval_at_freq(freqs, target_abs_db, fc), 3)
                err_val = round(float(np.interp(fc, freqs, target_err_curve)), 4)
                cp_entry["measured_db"] = meas_abs
                cp_entry["target_db"] = tgt_val
                cp_entry["error_vs_target_db"] = err_val
            cp_list.append(cp_entry)
            key = f"{int(fc)}" if fc.is_integer() else f"{fc:g}"
            cp_map[key] = dev

        # Passband flatness & Group Delay summary
        if np.any(pb_mask):
            pb_vals = rel_db[pb_mask]
            pb_min = round(float(np.min(pb_vals)), 3)
            pb_max = round(float(np.max(pb_vals)), 3)
            pb_ripple = round(float(np.max(np.abs(pb_vals))), 3)
            gd_pb = gd_ms[pb_mask]
            gd_mean_ms = round(float(np.median(gd_pb)), 4)
            gd_std_ms = round(float(np.std(gd_pb)), 4)
            gd_samples_common = round(gd_mean_ms * min(sr_dut, sr_ref) / 1000.0, 2)
        else:
            pb_min = pb_max = pb_ripple = 0.0
            gd_mean_ms = round(latency_ms, 4)
            gd_std_ms = 0.0
            gd_samples_common = round(latency_ms * min(sr_dut, sr_ref) / 1000.0, 2)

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

        if check_flatness and pb_ripple > passband_warn_db:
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
                "group_delay_ms_mean": gd_mean_ms,
                "group_delay_ms_std": gd_std_ms,
                "group_delay_samples": gd_samples_common,
                "passband_min_db": pb_min,
                "passband_max_db": pb_max,
                "passband_max_abs_dev_db": pb_ripple,
                "deviation_at_20khz_db": dev_20k,
                "f_minus_3db_hz": f_minus_3db,
                "max_target_error_db": max_target_err_db,
                "rms_target_error_db": rms_target_err_db,
                "target_gain_offset_db": target_gain_offset_db,
                "checkpoints": cp_list,
                "deviations_by_freq_hz": cp_map,
            }
        )

    primary = per_channel[0]
    worst_ripple = max(c["passband_max_abs_dev_db"] for c in per_channel)
    worst_target_err = (
        max(c["max_target_error_db"] for c in per_channel if c["max_target_error_db"] is not None)
        if has_target
        else None
    )
    return {
        "metrics": {
            "f_start_hz": f_start_hz,
            "f_end_hz": round(eff_f_end, 1),
            "sample_rate_dut": sr_dut,
            "sample_rate_ref": sr_ref,
            "cross_rate_mode": sr_dut != sr_ref,
            "demodulated_dsd_dut": demodulated_dut,
            "ref_freq_hz": ref_freq_hz,
            "latency_ms": primary["latency_ms"],
            "group_delay_ms_mean": primary["group_delay_ms_mean"],
            "group_delay_ms_std": primary["group_delay_ms_std"],
            "group_delay_samples": primary["group_delay_samples"],
            "passband_max_abs_dev_db": worst_ripple,
            "deviation_at_20khz_db": primary["deviation_at_20khz_db"],
            "f_minus_3db_hz": primary["f_minus_3db_hz"],
            "evaluate_flatness": check_flatness,
            "has_target_curve": has_target,
            "max_target_error_db": worst_target_err,
            "rms_target_error_db": primary["rms_target_error_db"],
            "target_tolerance_db": target_tolerance_db if has_target else None,
            "checkpoints": primary["checkpoints"],
            "deviations_by_freq_hz": primary["deviations_by_freq_hz"],
            "per_channel": per_channel,
        },
        "anomalies": anomalies,
        "plot_data": {
            "freqs": plot_freqs,
            "rel_db": plot_rel_db,
            "target_db": plot_target_db,
            "ir": plot_ir,
            "sample_rate": min(sr_dut, sr_ref),
            "f_start_hz": f_start_hz,
            "f_end_hz": eff_f_end,
            "checkpoints": primary["checkpoints"],
        },
    }
