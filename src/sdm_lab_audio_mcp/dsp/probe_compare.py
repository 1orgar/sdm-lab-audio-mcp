"""Cross-probe stage-to-stage comparison: sub-sample alignment, Null-Test, Welch FR, full-Nyquist OOB."""

from __future__ import annotations

from math import gcd
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import butter, firwin, resample_poly, sosfiltfilt, welch

from sdm_lab_audio_mcp.dsp.track_monitor import compute_true_peak_dbtp
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d, linear_to_db
from sdm_lab_audio_mcp.models import Anomaly

OOB_SUBBANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("22_48kHz", 22000.0, 48000.0),
    ("48_96kHz", 48000.0, 96000.0),
    ("96_192kHz", 96000.0, 192000.0),
    ("192_384kHz", 192000.0, 384000.0),
    ("384kHz_plus", 384000.0, 100_000_000.0),
)


def _high_precision_resample_1d(sig: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample 1D signal with >135 dB stopband & flat passband up to 20 kHz."""
    if sr_in == sr_out:
        return sig.astype(np.float64, copy=False)
    g = gcd(sr_out, sr_in)
    up = sr_out // g
    down = sr_in // g
    max_ratio = max(up, down)
    if max_ratio <= 64:
        half_len = 24 * max_ratio
        # Kaiser beta=14 gives >135 dB stopband attenuation and <1e-6 passband ripple;
        # scipy.signal.resample_poly expects unit-sum filter taps (handles `up` scaling internally).
        taps = firwin(
            2 * half_len + 1,
            cutoff=1.0 / float(max_ratio),
            window=("kaiser", 14.0),
        )
        return resample_poly(sig, up, down, window=taps)
    if max_ratio <= 256:
        return resample_poly(sig, up, down, window=("kaiser", 12.0))
    n_new = max(16, int(round(sig.shape[0] * (sr_out / float(sr_in)))))
    return np.interp(
        np.linspace(0.0, 1.0, n_new),
        np.linspace(0.0, 1.0, sig.shape[0]),
        sig,
    )


def _fractional_shift_fft(x: np.ndarray, shift_samples: float) -> np.ndarray:
    """Shift a 1D signal by `shift_samples` (positive shifts right/delays; negative advances left)."""
    if abs(shift_samples) < 1e-7:
        return x
    n = x.shape[0]
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n)
    phase = np.exp(-2j * np.pi * freqs * shift_samples)
    return np.fft.irfft(spec * phase, n=n)


def estimate_latency_and_polarity(
    x_a: np.ndarray,
    sr_a: int,
    x_b: np.ndarray,
    sr_b: int,
    max_lag_s: float = 1.0,
) -> tuple[float, float, bool]:
    """Estimate sub-sample propagation lag (ms) from A -> B and polarity via FFT cross-correlation.

    Positive lag_ms means B is delayed relative to A (`b[t + lag] ≈ a[t]`).
    """
    a = np.mean(ensure_2d(x_a), axis=1)
    b = np.mean(ensure_2d(x_b), axis=1)
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))

    target_sr = min(sr_a, sr_b, 96000)
    a_rs = _high_precision_resample_1d(a, sr_a, target_sr)
    b_rs = _high_precision_resample_1d(b, sr_b, target_sr)

    max_n = target_sr * 8
    n = min(a_rs.shape[0], b_rs.shape[0], max_n)
    if n < 64:
        return 0.0, 0.0, False
    a_rs = a_rs[:n]
    b_rs = b_rs[:n]

    norm_a = float(np.linalg.norm(a_rs))
    norm_b = float(np.linalg.norm(b_rs))
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0, 0.0, False

    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    fa = np.fft.rfft(a_rs, n=n_fft)
    fb = np.fft.rfft(b_rs, n=n_fft)
    cc = np.fft.irfft(fb * np.conj(fa), n=n_fft) / (norm_a * norm_b)

    max_lag = min(n - 1, int(round(max_lag_s * target_sr)))
    pos_part = cc[: max_lag + 1]
    neg_part = cc[n_fft - max_lag :]
    windowed = np.concatenate([neg_part, pos_part])
    lags = np.arange(-max_lag, max_lag + 1)

    best_idx = int(np.argmax(np.abs(windowed)))
    best_corr = float(windowed[best_idx])
    best_lag_int = int(lags[best_idx])

    # Parabolic sub-sample refinement around peak of |cc|
    delta = 0.0
    if 0 < best_idx < windowed.shape[0] - 1:
        y_m1 = abs(float(windowed[best_idx - 1]))
        y_0 = abs(float(windowed[best_idx]))
        y_p1 = abs(float(windowed[best_idx + 1]))
        denom = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom) > 1e-15:
            delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))

    lag_ms = 1000.0 * (best_lag_int + delta) / float(target_sr)
    polarity_inverted = best_corr < -0.5
    return lag_ms, best_corr, polarity_inverted


def align_pair_by_lag(
    sig_a: np.ndarray,
    sr_a: int,
    sig_b: np.ndarray,
    sr_b: int,
    lag_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim original-rate arrays (sig_a, sig_b) to their common time-aligned overlapping segment."""
    arr_a = ensure_2d(sig_a)
    arr_b = ensure_2d(sig_b)
    lag_s = lag_ms / 1000.0

    if lag_s >= 0.0:
        # B is delayed after A -> drop leading lag_s from B
        start_a = 0
        start_b = int(round(lag_s * sr_b))
    else:
        start_a = int(round((-lag_s) * sr_a))
        start_b = 0

    if start_a >= arr_a.shape[0] or start_b >= arr_b.shape[0]:
        return arr_a, arr_b

    rem_a_s = (arr_a.shape[0] - start_a) / float(sr_a)
    rem_b_s = (arr_b.shape[0] - start_b) / float(sr_b)
    common_s = min(rem_a_s, rem_b_s)
    if common_s <= 0.02:
        return arr_a, arr_b

    end_a = min(arr_a.shape[0], start_a + int(round(common_s * sr_a)))
    end_b = min(arr_b.shape[0], start_b + int(round(common_s * sr_b)))
    return arr_a[start_a:end_a], arr_b[start_b:end_b]


def _compute_audible_null_depth(
    sig_a_aligned: np.ndarray,
    sr_a: int,
    sig_b_aligned: np.ndarray,
    sr_b: int,
    polarity_inverted: bool,
) -> tuple[float | None, float]:
    """Compute audible-band (20 Hz - 20 kHz) Null-Test depth (dB) with sub-sample FFT refinement.

    Returns (audible_null_depth_db, refined_residual_shift_ms).
    """
    a = np.mean(ensure_2d(sig_a_aligned), axis=1)
    b = np.mean(ensure_2d(sig_b_aligned), axis=1)
    if polarity_inverted:
        b = -b

    sr_cmp = min(sr_a, sr_b, 96000)
    a_rs = _high_precision_resample_1d(a, sr_a, sr_cmp)
    b_rs = _high_precision_resample_1d(b, sr_b, sr_cmp)

    n = min(a_rs.shape[0], b_rs.shape[0])
    if n < max(256, int(0.1 * sr_cmp)):
        return None, 0.0
    a_rs = a_rs[:n] - float(np.mean(a_rs[:n]))
    b_rs = b_rs[:n] - float(np.mean(b_rs[:n]))

    # Trim resampler FIR edge region and apply an identical outer cosine taper to BOTH a_rs and b_rs
    # BEFORE band-pass filtering so the 20 Hz IIR filter sees zero endpoint mismatch!
    trim_edge = min(n // 8, max(32, int(round(0.015 * sr_cmp))))
    if n - 2 * trim_edge < 128:
        return None, 0.0
    a_work = a_rs[trim_edge : n - trim_edge].copy()
    b_work = b_rs[trim_edge : n - trim_edge].copy()
    n_w = a_work.shape[0]
    a_work -= float(np.mean(a_work))
    b_work -= float(np.mean(b_work))

    guard = min(n_w // 5, max(48, int(round(0.06 * sr_cmp))))
    if n_w - 2 * guard < 64:
        return None, 0.0
    taper_n = max(16, guard // 2)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper_n, dtype=np.float64) / float(taper_n)))
    a_work[:taper_n] *= ramp
    a_work[-taper_n:] *= ramp[::-1]
    b_work[:taper_n] *= ramp
    b_work[-taper_n:] *= ramp[::-1]

    # Band-pass to audible band (20 Hz .. min(20 kHz, 0.43 * sr_cmp))
    hi_cut = min(20000.0, sr_cmp * 0.43)
    lo_cut = 20.0
    if hi_cut <= lo_cut * 2.0:
        return None, 0.0
    sos = butter(4, [lo_cut, hi_cut], btype="bandpass", fs=float(sr_cmp), output="sos")
    a_bp = sosfiltfilt(sos, a_work)
    b_bp = sosfiltfilt(sos, b_work)

    # Re-taper outer edges of b_bp before zero-padded FFT fractional shift
    b_tapered = b_bp.copy()
    b_tapered[:taper_n] *= ramp
    b_tapered[-taper_n:] *= ramp[::-1]

    a_core = a_bp[guard : n_w - guard]
    a_rms = float(np.sqrt(np.mean(a_core * a_core)))
    if a_rms < 1e-9:
        return None, 0.0

    # Precompute rFFT of tapered b_bp once for ultra-fast sub-sample optimization
    n_fft_sh = 1 << int(np.ceil(np.log2(n_w + 2 * taper_n)))
    b_spec = np.fft.rfft(b_tapered, n=n_fft_sh)
    sh_freqs = np.fft.rfftfreq(n_fft_sh)

    # Refine sub-sample fractional shift delta in [-2.5, +2.5] samples
    def _null_rms(delta_samples: float) -> float:
        phase = np.exp(2j * np.pi * sh_freqs * delta_samples)
        b_sh = np.fft.irfft(b_spec * phase, n=n_fft_sh)[:n_w]
        b_core = b_sh[guard : n_w - guard]
        denom = float(np.dot(b_core, b_core))
        if denom < 1e-20:
            return 1.0
        g_opt = float(np.dot(a_core, b_core)) / denom
        diff = (b_core * g_opt) - a_core
        return float(np.sqrt(np.mean(diff * diff)))

    opt = minimize_scalar(_null_rms, bounds=(-2.5, 2.5), method="bounded", options={"xatol": 1e-6})
    best_delta = float(opt.x)
    best_res_rms = float(opt.fun)
    null_db = float(max(20.0 * np.log10(max(best_res_rms, 1e-15) / a_rms), -240.0))
    return round(null_db, 2), (best_delta / float(sr_cmp)) * 1000.0


def _welch_nperseg_for_sr(sr: int, n_samples: int) -> int:
    """Scale Welch segment length to maintain ~11.7 Hz resolution even at 768 kHz (65536)."""
    target = 1 << int(np.ceil(np.log2(max(float(sr) / 12.0, 256.0))))
    desired = min(131072, max(4096, target))
    max_pow2 = 1 << int(np.floor(np.log2(max(n_samples, 256))))
    return min(desired, max(256, max_pow2))


def _compute_oob_summary(freqs: np.ndarray, psd: np.ndarray, sr: int) -> tuple[float | None, dict[str, float]]:
    """Compute total OOB energy up to 0.98*Nyquist plus sub-band breakdown."""
    nyq = sr * 0.5
    if nyq <= 24000.0:
        return None, {}
    hi_total = nyq * 0.98
    m_tot = (freqs >= 22000.0) & (freqs <= hi_total)
    total_db: float | None = None
    if np.any(m_tot):
        total_db = round(float(10.0 * np.log10(max(float(np.sum(psd[m_tot])), 1e-24))), 2)

    subbands: dict[str, float] = {}
    for name, lo, hi in OOB_SUBBANDS_HZ:
        if lo >= hi_total:
            continue
        hi_eff = min(hi, hi_total)
        m = (freqs >= lo) & (freqs < hi_eff)
        if np.any(m):
            subbands[name] = round(float(10.0 * np.log10(max(float(np.sum(psd[m])), 1e-24))), 2)
    return total_db, subbands


def compare_probe_captures(
    sig_a: np.ndarray,
    sr_a: int,
    sig_b: np.ndarray,
    sr_b: int,
    probe_a_id: str = "probe_a",
    probe_b_id: str = "probe_b",
    max_fr_deviation_warn_db: float = 1.5,
    max_lag_s: float = 1.0,
    auto_align: bool = True,
) -> dict[str, Any]:
    """Compare two audio-chain probe captures (stage A -> stage B) with optional auto-alignment & Null-Test."""
    arr_a = ensure_2d(sig_a)
    arr_b = ensure_2d(sig_b)

    lag_ms, corr_peak, polarity_inverted = estimate_latency_and_polarity(
        arr_a, sr_a, arr_b, sr_b, max_lag_s=max_lag_s
    )

    if auto_align and abs(corr_peak) > 0.15:
        use_a, use_b = align_pair_by_lag(arr_a, sr_a, arr_b, sr_b, lag_ms=lag_ms)
    else:
        use_a, use_b = arr_a, arr_b

    audible_null_db, fine_shift_ms = _compute_audible_null_depth(
        use_a, sr_a, use_b, sr_b, polarity_inverted=polarity_inverted
    )
    refined_lag_ms = lag_ms + (fine_shift_ms if auto_align and abs(corr_peak) > 0.15 else 0.0)

    rms_a = linear_to_db(float(np.sqrt(np.mean(use_a * use_a))))
    rms_b = linear_to_db(float(np.sqrt(np.mean(use_b * use_b))))
    peak_a = linear_to_db(float(np.max(np.abs(use_a))))
    peak_b = linear_to_db(float(np.max(np.abs(use_b))))
    tp_a, _ = compute_true_peak_dbtp(use_a, oversample=4)
    tp_b, _ = compute_true_peak_dbtp(use_b, oversample=4)

    gain_delta_db = rms_b - rms_a
    peak_delta_db = peak_b - peak_a
    tp_delta_db = tp_b - tp_a

    # Welch PSD with SR-scaled nperseg (~11.7 Hz bin spacing even at 768 kHz!)
    mono_a = np.mean(use_a, axis=1)
    mono_b = np.mean(use_b, axis=1)
    nperseg_a = _welch_nperseg_for_sr(sr_a, mono_a.shape[0])
    nperseg_b = _welch_nperseg_for_sr(sr_b, mono_b.shape[0])
    freqs_a, psd_a = welch(mono_a, fs=float(sr_a), window="hann", nperseg=nperseg_a, scaling="spectrum")
    freqs_b, psd_b = welch(mono_b, fs=float(sr_b), window="hann", nperseg=nperseg_b, scaling="spectrum")

    common_hi = min(sr_a, sr_b) * 0.5 * 0.92
    band_edges = [20.0, 60.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0, 12000.0, 20000.0]
    band_deltas_db: dict[str, float] = {}
    raw_deltas: list[float] = []

    for lo, hi in zip(band_edges[:-1], band_edges[1:], strict=True):
        if lo >= common_hi:
            break
        hi_eff = min(hi, common_hi)
        ma = (freqs_a >= lo) & (freqs_a < hi_eff)
        mb = (freqs_b >= lo) & (freqs_b < hi_eff)
        if np.any(ma) and np.any(mb):
            pa = float(np.sum(psd_a[ma]))
            pb = float(np.sum(psd_b[mb]))
            if pa > 1e-10 or pb > 1e-10:
                delta = float(np.clip(10.0 * np.log10(max(pb, 1e-16) / max(pa, 1e-16)), -80.0, 80.0))
                label = f"{int(lo)}_{int(hi_eff)}Hz"
                band_deltas_db[label] = round(delta, 2)
                raw_deltas.append(delta)

    fr_max_dev_db: float | None = None
    if len(raw_deltas) >= 2:
        med_gain = float(np.median(raw_deltas))
        fr_max_dev_db = round(float(max(abs(d - med_gain) for d in raw_deltas)), 2)

    oob_a_db, oob_bands_a = _compute_oob_summary(freqs_a, psd_a, sr_a)
    oob_b_db, oob_bands_b = _compute_oob_summary(freqs_b, psd_b, sr_b)
    oob_delta_db = (
        round(oob_b_db - oob_a_db, 2)
        if (oob_a_db is not None and oob_b_db is not None)
        else None
    )

    anomalies: list[Anomaly] = []
    if polarity_inverted:
        anomalies.append(
            Anomaly(
                kind="polarity_inverted",
                severity="warn",
                probe_id=probe_b_id,
                details=(
                    f"Inverted polarity detected between '{probe_a_id}' and '{probe_b_id}' "
                    f"(cross-correlation peak={corr_peak:.3f} at lag={refined_lag_ms:+.2f} ms)"
                ),
            )
        )
    if fr_max_dev_db is not None and fr_max_dev_db > max_fr_deviation_warn_db:
        anomalies.append(
            Anomaly(
                kind="freq_response_deviation",
                severity="warn" if fr_max_dev_db < 6.0 else "critical",
                level_db=fr_max_dev_db,
                probe_id=probe_b_id,
                details=(
                    f"Frequency response deviation {fr_max_dev_db:.2f} dB between "
                    f"'{probe_a_id}' and '{probe_b_id}' across active bands"
                ),
            )
        )
    if oob_delta_db is not None and oob_delta_db > 15.0:
        anomalies.append(
            Anomaly(
                kind="high_oob_noise",
                severity="warn",
                level_db=oob_b_db,
                probe_id=probe_b_id,
                details=(
                    f"Stage '{probe_b_id}' increased ultrasonic (>22 kHz) energy by "
                    f"+{oob_delta_db:.1f} dB relative to '{probe_a_id}' ({oob_a_db} -> {oob_b_db} dBFS)"
                ),
            )
        )

    return {
        "metrics": {
            "probe_a": probe_a_id,
            "probe_b": probe_b_id,
            "sample_rate_a": sr_a,
            "sample_rate_b": sr_b,
            "auto_aligned": bool(auto_align and abs(corr_peak) > 0.15),
            "latency_ms": round(refined_lag_ms, 3),
            "correlation_peak": round(corr_peak, 4),
            "polarity_inverted": polarity_inverted,
            "audible_null_depth_db": audible_null_db,
            "rms_a_dbfs": round(rms_a, 2),
            "rms_b_dbfs": round(rms_b, 2),
            "gain_delta_db": round(gain_delta_db, 2),
            "peak_delta_db": round(peak_delta_db, 2),
            "true_peak_delta_dbtp": round(tp_delta_db, 2),
            "fr_max_deviation_db": fr_max_dev_db,
            "band_deltas_db": band_deltas_db,
            "oob_a_dbfs": oob_a_db,
            "oob_b_dbfs": oob_b_db,
            "oob_delta_db": oob_delta_db,
            "oob_bands_a_dbfs": oob_bands_a,
            "oob_bands_b_dbfs": oob_bands_b,
        },
        "anomalies": anomalies,
        "aligned_a": use_a,
        "aligned_b": use_b,
    }
