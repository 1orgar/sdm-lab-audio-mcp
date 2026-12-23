"""Mastering dynamics, ITU-R BS.1770-4 LUFS/LRA, 16x True Peak, clipped plateaus, & DRC/De-Esser metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from sdm_lab_audio_mcp.audio.dsd import demodulate_dsd_to_pcm, is_1bit_bipolar_dsd
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d, linear_to_db
from sdm_lab_audio_mcp.models import Anomaly


def _bs1770_k_weighting_sos(sample_rate: float) -> np.ndarray:
    """Build exact ITU-R BS.1770-4 K-weighting 2-stage biquad SOS for arbitrary sample rate."""
    fs = float(sample_rate)
    # Stage 1: Acoustic head-model high shelf (+3.99984 dB, f0=1681.97 Hz, Q=0.707175)
    db = 3.999843853973347
    f0_1 = 1681.974450955533
    q_1 = 0.7071752369554196
    k1 = float(np.tan(np.pi * f0_1 / fs))
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0_1 = 1.0 + k1 / q_1 + k1 * k1
    b0_1 = (vh + vb * k1 / q_1 + k1 * k1) / a0_1
    b1_1 = 2.0 * (k1 * k1 - vh) / a0_1
    b2_1 = (vh - vb * k1 / q_1 + k1 * k1) / a0_1
    a1_1 = 2.0 * (k1 * k1 - 1.0) / a0_1
    a2_1 = (1.0 - k1 / q_1 + k1 * k1) / a0_1

    # Stage 2: Revised Low-frequency B-weighting (RLB) high-pass (f0=38.1355 Hz, Q=0.500327)
    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k2 = float(np.tan(np.pi * f0_2 / fs))
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    b0_2 = 1.0 / a0_2
    b1_2 = -2.0 / a0_2
    b2_2 = 1.0 / a0_2
    a1_2 = 2.0 * (k2 * k2 - 1.0) / a0_2
    a2_2 = (1.0 - k2 / q_2 + k2 * k2) / a0_2

    return np.array(
        [
            [b0_1, b1_1, b2_1, 1.0, a1_1, a2_1],
            [b0_2, b1_2, b2_2, 1.0, a1_2, a2_2],
        ],
        dtype=np.float64,
    )


def compute_bs1770_loudness(signal: np.ndarray, sample_rate: float) -> dict[str, float]:
    """Compute ITU-R BS.1770-4 integrated, momentary-max, short-term-max LUFS, and EBU R128 LRA (LU)."""
    arr = ensure_2d(signal)
    n_samples, n_ch = arr.shape
    sr = float(sample_rate)

    sos = _bs1770_k_weighting_sos(sr)
    filtered = sosfilt(sos, arr, axis=0)
    sq = filtered * filtered

    # Channel weights G_c (L, R, C = 1.0; Ls, Rs = 1.41; LFE = 0.0 for 5.1)
    weights = np.ones(n_ch, dtype=np.float64)
    if n_ch >= 6:
        weights[3] = 0.0
        weights[4] = 1.41
        weights[5] = 1.41
    weighted_sq = np.sum(sq * weights[np.newaxis, :], axis=1)

    hop_n = max(1, int(round(0.100 * sr)))
    win_400_n = max(1, int(round(0.400 * sr)))
    win_3s_n = max(1, int(round(3.000 * sr)))

    # Prefix sum for O(N) sliding window mean-square power
    csum = np.concatenate(([0.0], np.cumsum(weighted_sq)))

    def _block_powers(win_len: int) -> np.ndarray:
        if n_samples < win_len:
            return np.array([float(np.mean(weighted_sq))], dtype=np.float64)
        starts = np.arange(0, n_samples - win_len + 1, hop_n)
        ends = starts + win_len
        return (csum[ends] - csum[starts]) / float(win_len)

    p_400 = _block_powers(win_400_n)
    l_400 = -0.691 + 10.0 * np.log10(np.maximum(p_400, 1e-18))
    momentary_max = float(np.max(l_400))

    # Two-stage BS.1770-4 gating for Integrated LUFS
    abs_mask = l_400 > -70.0
    if np.any(abs_mask):
        z_abs_mean = float(np.mean(p_400[abs_mask]))
        gamma_r = -0.691 + 10.0 * np.log10(max(z_abs_mean, 1e-18)) - 10.0
        rel_mask = abs_mask & (l_400 > gamma_r)
        if np.any(rel_mask):
            integrated = -0.691 + 10.0 * np.log10(max(float(np.mean(p_400[rel_mask])), 1e-18))
        else:
            integrated = -0.691 + 10.0 * np.log10(max(z_abs_mean, 1e-18))
    else:
        integrated = -120.0

    # Short-term (3.0 s) & EBU R128 LRA
    p_3s = _block_powers(win_3s_n)
    l_3s = -0.691 + 10.0 * np.log10(np.maximum(p_3s, 1e-18))
    short_term_max = float(np.max(l_3s))

    st_abs = l_3s > -70.0
    if np.count_nonzero(st_abs) >= 2:
        st_mean = float(np.mean(p_3s[st_abs]))
        st_rel_thr = -0.691 + 10.0 * np.log10(max(st_mean, 1e-18)) - 20.0
        st_valid = l_3s[st_abs & (l_3s >= st_rel_thr)]
        if st_valid.size >= 2:
            lra_lu = float(np.percentile(st_valid, 95.0) - np.percentile(st_valid, 10.0))
        else:
            lra_lu = 0.0
    else:
        lra_lu = 0.0

    return {
        "integrated_lufs": round(integrated, 2),
        "short_term_max_lufs": round(short_term_max, 2),
        "momentary_max_lufs": round(momentary_max, 2),
        "lra_lu": round(max(0.0, lra_lu), 2),
    }


def compute_true_peak_16x(signal: np.ndarray) -> tuple[float, int]:
    """Compute chunked 16x Sinc-interpolated True Peak (dBTP) & ISP over (> 1.0) count."""
    arr = ensure_2d(signal)
    n_samples = arr.shape[0]
    if n_samples == 0:
        return -240.0, 0

    chunk_n = 65536
    overlap = 256
    max_peak = 0.0
    isp_overs = 0

    pos = 0
    while pos < n_samples:
        i0 = max(0, pos - overlap)
        i1 = min(n_samples, pos + chunk_n + overlap)
        seg = arr[i0:i1]
        up = resample_poly(seg, 16, 1, axis=0, window=("kaiser", 12.0))
        # Slice out only the non-overlapping valid interior region
        u_start = (pos - i0) * 16
        u_end = u_start + min(chunk_n, n_samples - pos) * 16
        valid = np.abs(up[u_start:u_end])
        if valid.size > 0:
            max_peak = max(max_peak, float(np.max(valid)))
            isp_overs += int(np.count_nonzero(valid > 1.0))
        pos += chunk_n

    return float(linear_to_db(max_peak)), isp_overs


def count_clipped_plateaus(
    signal: np.ndarray,
    shelf_min_abs: float = 0.95,
    flat_eps: float = 1e-4,
    hard_clip_abs: float = 0.9995,
) -> dict[str, int]:
    """Count flat clipped plateaus (length 2, 3..5, 6+ samples) caused by brickwall clipping / limiting."""
    arr = ensure_2d(signal)
    len_2 = 0
    len_3_to_5 = 0
    len_6_plus = 0
    max_run = 0

    for ch in range(arr.shape[1]):
        x = arr[:, ch]
        if x.shape[0] < 2:
            continue
        # A flat plateau sample either sits at hard full-scale OR is identical (within flat_eps) to neighbor at >= shelf_min_abs
        same_as_next = (np.abs(np.diff(x)) <= flat_eps) & (np.abs(x[:-1]) >= shelf_min_abs) & (np.abs(x[1:]) >= shelf_min_abs)
        is_flat = np.zeros(x.shape[0], dtype=bool)
        is_flat[:-1] |= same_as_next
        is_flat[1:] |= same_as_next
        is_flat |= np.abs(x) >= hard_clip_abs

        if not np.any(is_flat):
            continue
        pad = np.concatenate(([False], is_flat, [False]))
        edges = np.diff(pad.astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        for s, e in zip(starts, ends, strict=True):
            r = int(e - s)
            if r < 2:
                continue
            max_run = max(max_run, r)
            if r == 2:
                len_2 += 1
            elif r <= 5:
                len_3_to_5 += 1
            else:
                len_6_plus += 1

    return {
        "len_2": len_2,
        "len_3_to_5": len_3_to_5,
        "len_6_plus": len_6_plus,
        "total_plateaus": len_2 + len_3_to_5 + len_6_plus,
        "max_plateau_samples": max_run,
    }


def compute_dr_tt_score(signal: np.ndarray, sample_rate: float) -> float:
    """Compute TT Dynamic Range Meter score (dB) across 3 s (or 1 s for short clips) blocks."""
    arr = ensure_2d(signal)
    n_samples, n_ch = arr.shape
    sr = float(sample_rate)
    blk_s = 3.0 if (n_samples / sr) >= 6.0 else 0.5
    blk_n = max(64, int(round(blk_s * sr)))
    n_blks = max(1, n_samples // blk_n)

    dr_channels: list[float] = []
    for ch in range(n_ch):
        x = arr[: n_blks * blk_n, ch].reshape(n_blks, blk_n)
        # TT DR definition uses sqrt(2) * RMS per block (sine-normalized RMS)
        rms_b = np.sqrt(2.0 * np.mean(x * x, axis=1))
        peaks_b = np.max(np.abs(x), axis=1)

        k_top = max(1, int(np.ceil(0.20 * n_blks)))
        top_rms = np.sort(rms_b)[-k_top:]
        rms_20 = float(np.sqrt(np.mean(top_rms * top_rms)))

        sorted_pk = np.sort(peaks_b)
        ref_pk = float(sorted_pk[-2]) if sorted_pk.size >= 2 else float(sorted_pk[-1])
        if rms_20 > 1e-12 and ref_pk > 1e-12:
            dr_channels.append(max(0.0, float(20.0 * np.log10(ref_pk / rms_20))))
    return round(float(np.mean(dr_channels)), 2) if dr_channels else 0.0


def _band_energy_dbfs(arr: np.ndarray, sr: float, f_lo: float, f_hi: float) -> float:
    """Measure integrated RMS level (dBFS) inside [f_lo, f_hi] Hz."""
    nyq = sr * 0.5
    if f_lo >= nyq * 0.95 or arr.shape[0] < 64:
        return -240.0
    hi = min(f_hi, nyq * 0.95)
    if hi <= f_lo * 1.05:
        return -240.0
    sos = butter(4, [f_lo, hi], btype="bandpass", fs=sr, output="sos")
    bp = sosfilt(sos, arr, axis=0)
    return float(linear_to_db(float(np.sqrt(np.mean(bp * bp)))))


def _estimate_attack_release_ms(
    in_env_db: np.ndarray,
    gain_db: np.ndarray,
    dt_ms: float,
) -> tuple[float | None, float | None]:
    """Estimate DRC/limiter attack_ms & release_ms from largest input step edges (> 8 dB)."""
    if in_env_db.size < 20:
        return None, None
    # Smooth step detector across 5 frames
    span = min(5, max(1, int(round(10.0 / max(dt_ms, 0.5)))))
    diff_in = in_env_db[span:] - in_env_db[:-span]

    attack_ms: float | None = None
    release_ms: float | None = None

    # Rising step -> attack
    up_idx = int(np.argmax(diff_in))
    if diff_in[up_idx] >= 8.0:
        start = up_idx
        pre_g = float(np.median(gain_db[max(0, start - 5) : start + 1]))
        post_end = min(gain_db.size, start + int(round(400.0 / max(dt_ms, 0.5))))
        if post_end > start + 6:
            tail_start = max(start + 3, post_end - max(3, (post_end - start) // 4))
            post_g = float(np.median(gain_db[tail_start:post_end]))
            delta_g = post_g - pre_g
            if abs(delta_g) >= 1.5:
                seg = gain_db[start:post_end]
                prog = (seg - pre_g) / delta_g
                i10 = np.flatnonzero(prog >= 0.10)
                i90 = np.flatnonzero(prog >= 0.90)
                if i10.size > 0 and i90.size > 0 and i90[0] >= i10[0]:
                    attack_ms = round(max(dt_ms, float(i90[0] - i10[0]) * dt_ms), 2)

    # Falling step -> release
    dn_idx = int(np.argmin(diff_in))
    if diff_in[dn_idx] <= -8.0:
        start = dn_idx
        pre_g = float(np.median(gain_db[max(0, start - 5) : start + 1]))
        post_end = min(gain_db.size, start + int(round(800.0 / max(dt_ms, 0.5))))
        if post_end > start + 6:
            tail_start = max(start + 3, post_end - max(3, (post_end - start) // 4))
            post_g = float(np.median(gain_db[tail_start:post_end]))
            delta_g = post_g - pre_g
            if abs(delta_g) >= 1.5:
                seg = gain_db[start:post_end]
                prog = (seg - pre_g) / delta_g
                i10 = np.flatnonzero(prog >= 0.10)
                i90 = np.flatnonzero(prog >= 0.90)
                if i10.size > 0 and i90.size > 0 and i90[0] >= i10[0]:
                    release_ms = round(max(dt_ms, float(i90[0] - i10[0]) * dt_ms), 2)

    return attack_ms, release_ms


def measure_dynamics_and_lufs(
    signal: np.ndarray,
    sample_rate: float,
    input_signal: np.ndarray | None = None,
    input_sample_rate: float | None = None,
    true_peak_limit_dbtp: float = 0.0,
    trace_points: int = 48,
) -> dict[str, Any]:
    """Measure BS.1770-4 LUFS/LRA, 16x True Peak, clipped plateaus, Crest/TT-DR, & optional input->output DRC trace."""
    arr = ensure_2d(signal)
    sr = float(sample_rate)
    if is_1bit_bipolar_dsd(arr, sr):
        arr, demod_sr = demodulate_dsd_to_pcm(arr, int(round(sr)), cutoff_hz=35000.0)
        sr = float(demod_sr)

    lufs = compute_bs1770_loudness(arr, sr)
    rms_lin = float(np.sqrt(np.mean(arr * arr)))
    peak_lin = float(np.max(np.abs(arr)))
    rms_dbfs = round(linear_to_db(rms_lin), 2)
    sample_peak_dbfs = round(linear_to_db(peak_lin), 3)
    crest_factor_db = round(sample_peak_dbfs - rms_dbfs, 2)
    dr_tt = compute_dr_tt_score(arr, sr)
    tp_16x_dbtp, isp_overs = compute_true_peak_16x(arr)
    plateaus = count_clipped_plateaus(arr)

    anomalies: list[Anomaly] = []
    if tp_16x_dbtp > true_peak_limit_dbtp + 0.05:
        anomalies.append(
            Anomaly(
                kind="true_peak_over",
                severity="critical" if tp_16x_dbtp > true_peak_limit_dbtp + 0.5 else "warn",
                level_db=round(tp_16x_dbtp, 2),
                details=(
                    f"16x True Peak {tp_16x_dbtp:+.2f} dBTP exceeds limit {true_peak_limit_dbtp:+.2f} dBTP "
                    f"({isp_overs} ISP overs > 0 dBFS)"
                ),
            )
        )
    if plateaus["len_6_plus"] > 0:
        anomalies.append(
            Anomaly(
                kind="clipped_plateaus",
                severity="warn",
                details=(
                    f"Clipped flat plateaus detected: len_2={plateaus['len_2']}, "
                    f"len_3_to_5={plateaus['len_3_to_5']}, len_6_plus={plateaus['len_6_plus']} "
                    f"(max={plateaus['max_plateau_samples']} samples)"
                ),
            )
        )

    metrics: dict[str, Any] = {
        "duration_s": round(arr.shape[0] / sr, 4),
        "sample_rate": int(round(sr)),
        "channels": int(arr.shape[1]),
        **lufs,
        "rms_dbfs": rms_dbfs,
        "sample_peak_dbfs": sample_peak_dbfs,
        "true_peak_16x_dbtp": round(tp_16x_dbtp, 2),
        "isp_over_count": isp_overs,
        "crest_factor_db": crest_factor_db,
        "dr_tt_score": dr_tt,
        "clipped_plateau_runs": plateaus,
    }

    # Optional input -> output dynamic processor differential (DRC / Limiter / De-Clipper / De-Esser)
    if input_signal is not None:
        in_arr = ensure_2d(input_signal)
        in_sr = float(input_sample_rate or sr)
        if is_1bit_bipolar_dsd(in_arr, in_sr):
            in_arr, in_demod_sr = demodulate_dsd_to_pcm(in_arr, int(round(in_sr)), cutoff_hz=35000.0)
            in_sr = float(in_demod_sr)

        in_lufs = compute_bs1770_loudness(in_arr, in_sr)
        in_tp_16x, in_isp_overs = compute_true_peak_16x(in_arr)
        in_plateaus = count_clipped_plateaus(in_arr)
        in_dr_tt = compute_dr_tt_score(in_arr, in_sr)

        # Fine 5 ms RMS envelopes for attack/release + compact <= 50-point trace for JSON
        common_dur = min(arr.shape[0] / sr, in_arr.shape[0] / in_sr)
        dt_fine_s = 0.005
        n_fine = max(4, int(common_dur / dt_fine_s))

        def _env_db(sig: np.ndarray, s_rate: float, n_frames: int, step_s: float) -> np.ndarray:
            mono = np.mean(sig, axis=1)
            out = np.empty(n_frames, dtype=np.float64)
            for i in range(n_frames):
                a = int(round(i * step_s * s_rate))
                b = min(mono.shape[0], max(a + 1, int(round((i + 1) * step_s * s_rate))))
                seg = mono[a:b]
                out[i] = linear_to_db(float(np.sqrt(np.mean(seg * seg))))
            return out

        in_fine = _env_db(in_arr, in_sr, n_fine, dt_fine_s)
        out_fine = _env_db(arr, sr, n_fine, dt_fine_s)
        gain_fine = out_fine - in_fine
        attack_ms, release_ms = _estimate_attack_release_ms(in_fine, gain_fine, dt_ms=dt_fine_s * 1000.0)

        n_pts = max(2, min(int(trace_points), 56, n_fine))
        step_coarse = common_dur / float(n_pts)
        in_coarse = _env_db(in_arr, in_sr, n_pts, step_coarse)
        out_coarse = _env_db(arr, sr, n_pts, step_coarse)
        gain_coarse = out_coarse - in_coarse
        trace_times = [round((i + 0.5) * step_coarse, 4) for i in range(n_pts)]

        # Sibilance band (5 - 10 kHz) delta & midband-normalized de-essing delta
        sib_in = _band_energy_dbfs(in_arr, in_sr, 5000.0, 10000.0)
        sib_out = _band_energy_dbfs(arr, sr, 5000.0, 10000.0)
        mid_in = _band_energy_dbfs(in_arr, in_sr, 200.0, 2000.0)
        mid_out = _band_energy_dbfs(arr, sr, 200.0, 2000.0)
        sib_delta_db = round(sib_out - sib_in, 2)
        sib_relative_delta_db = round((sib_out - sib_in) - (mid_out - mid_in), 2)

        in_3p = in_plateaus["len_3_to_5"] + in_plateaus["len_6_plus"]
        out_3p = plateaus["len_3_to_5"] + plateaus["len_6_plus"]
        plateau_red_pct = round(100.0 * (in_3p - out_3p) / float(in_3p), 2) if in_3p > 0 else None

        active_gain = gain_fine[in_fine > -75.0]
        if active_gain.size == 0:
            active_gain = gain_fine

        metrics["processor_comparison"] = {
            "input_integrated_lufs": in_lufs["integrated_lufs"],
            "lufs_delta_lu": round(lufs["integrated_lufs"] - in_lufs["integrated_lufs"], 2),
            "lra_delta_lu": round(lufs["lra_lu"] - in_lufs["lra_lu"], 2),
            "dr_tt_delta_db": round(dr_tt - in_dr_tt, 2),
            "input_true_peak_16x_dbtp": round(in_tp_16x, 2),
            "true_peak_delta_db": round(tp_16x_dbtp - in_tp_16x, 2),
            "input_isp_over_count": in_isp_overs,
            "input_clipped_plateau_runs": in_plateaus,
            "plateau_3plus_reduction_pct": plateau_red_pct,
            "gain_delta_min_db": round(float(np.min(active_gain)), 2),
            "gain_delta_max_db": round(float(np.max(active_gain)), 2),
            "gain_delta_mean_db": round(float(np.mean(active_gain)), 2),
            "attack_ms": attack_ms,
            "release_ms": release_ms,
            "sibilance_5_10khz_delta_db": sib_delta_db,
            "sibilance_relative_delta_db": sib_relative_delta_db,
            "trace_times_s": trace_times,
            "gain_reduction_trace_db": [round(float(v), 2) for v in gain_coarse],
        }

    return {"metrics": metrics, "anomalies": anomalies}
