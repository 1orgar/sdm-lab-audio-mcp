"""Audio & Sigma-Delta Modulator (SDM) spectral metrics.

Implements THD, THD+N, SNR, SINAD, ENOB, DC offset, out-of-band noise shaping,
and CCIF / SMPTE IMD using Blackman-Harris 7-term windowing for asynchronous clocks.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sdm_lab_audio_mcp.audio.dsd import compute_dsd_stability_metrics, is_1bit_bipolar_dsd
from sdm_lab_audio_mcp.dsp.glitches import detect_digital_clipping
from sdm_lab_audio_mcp.dsp.spurs import detect_spurs_welch_channel
from sdm_lab_audio_mcp.dsp.windowing import (
    SpectrumResult,
    compute_rfft_spectrum,
    ensure_2d,
    integrate_lobe_power,
    interpolate_peak,
    linear_to_db,
    power_to_dbfs_sine,
)
from sdm_lab_audio_mcp.models import Anomaly

EPS_POWER = 1e-24


def _find_peak_bin_in_range(
    spec: SpectrumResult,
    f_lo: float,
    f_hi: float,
) -> int:
    mask = (spec.freqs >= f_lo) & (spec.freqs <= f_hi)
    idxs = np.flatnonzero(mask)
    if idxs.size == 0:
        raise ValueError(f"No FFT bins found in frequency range [{f_lo}, {f_hi}] Hz")
    best_rel = int(np.argmax(spec.power_rms[idxs]))
    return int(idxs[best_rel])


def _measure_sine_single_channel(
    x: np.ndarray,
    sample_rate: float,
    channel: int,
    expected_freq_hz: float | None = None,
    audio_band_hz: tuple[float, float] = (20.0, 20000.0),
    oob_band_hz: tuple[float, float] | None = None,
    max_harmonics: int = 10,
    window: str = "bh7",
    calibration_offset_db: float = 0.0,
    skip_pcm_clip_check: bool = False,
) -> tuple[dict[str, Any], list[Anomaly]]:
    sig = np.asarray(x, dtype=np.float64)
    dc_linear = float(np.mean(sig))
    dc_dbfs = linear_to_db(abs(dc_linear))
    peak_linear = float(np.max(np.abs(sig)))
    peak_dbfs = linear_to_db(peak_linear) + calibration_offset_db
    rms_linear = float(np.sqrt(np.mean(sig * sig)))
    rms_dbfs = linear_to_db(rms_linear) + calibration_offset_db

    spec = compute_rfft_spectrum(sig, sample_rate, window=window, remove_dc=True)
    hw = spec.window.main_lobe_half_width
    nyquist = sample_rate * 0.5
    band_lo = max(audio_band_hz[0], spec.df_hz * (hw + 2))
    band_hi = min(audio_band_hz[1], nyquist * 0.99)

    # Locate fundamental tone
    if expected_freq_hz is not None and expected_freq_hz > 0:
        search_span = max(expected_freq_hz * 0.12, 25.0)
        f_search_lo = max(band_lo, expected_freq_hz - search_span)
        f_search_hi = min(band_hi, expected_freq_hz + search_span)
        fund_bin = _find_peak_bin_in_range(spec, f_search_lo, f_search_hi)
    else:
        fund_bin = _find_peak_bin_in_range(spec, band_lo, band_hi)

    fund_hz, _, _ = interpolate_peak(spec.freqs, spec.mag_linear, fund_bin, log_interp=True)
    fund_power = integrate_lobe_power(spec.power_rms, fund_bin, hw)
    fund_dbfs = power_to_dbfs_sine(fund_power) + calibration_offset_db

    # Build in-band mask
    in_band_mask = (spec.freqs >= band_lo) & (spec.freqs <= band_hi)
    in_band_mask[: min(spec.freqs.shape[0], hw + 2)] = False

    noise_mask = in_band_mask.copy()
    # Exclude fundamental lobe from noise mask
    lo_f = max(0, fund_bin - hw)
    hi_f = min(spec.freqs.shape[0] - 1, fund_bin + hw)
    noise_mask[lo_f : hi_f + 1] = False

    # Measure harmonics 2..max_harmonics inside audio band
    harmonics_dbc: dict[str, float] = {}
    harm_power_total = 0.0
    n_bins = spec.freqs.shape[0]
    for h in range(2, max_harmonics + 1):
        fh = fund_hz * h
        if fh >= band_hi:
            break
        h_center = int(round(fh / spec.df_hz))
        # Allow +/- 2 bins refinement around expected harmonic bin
        ref_lo = max(1, h_center - 2)
        ref_hi = min(n_bins - 1, h_center + 2)
        if ref_hi < ref_lo:
            continue
        h_bin = ref_lo + int(np.argmax(spec.power_rms[ref_lo : ref_hi + 1]))
        h_power = integrate_lobe_power(spec.power_rms, h_bin, hw)
        harm_power_total += h_power
        h_dbc = float(10.0 * np.log10(max(h_power, EPS_POWER) / max(fund_power, EPS_POWER)))
        harmonics_dbc[f"H{h}"] = round(h_dbc, 2)

        # Exclude harmonic lobe from noise mask
        noise_mask[max(0, h_bin - hw) : min(n_bins, h_bin + hw + 1)] = False

    # Integrate in-band noise power with small area-compensation for masked lobes
    total_band_bins = int(np.count_nonzero(in_band_mask))
    unmasked_bins = int(np.count_nonzero(noise_mask))
    raw_noise_power = float(np.sum(spec.power_rms[noise_mask])) if unmasked_bins > 0 else EPS_POWER
    if unmasked_bins > 0 and total_band_bins > unmasked_bins:
        noise_power = raw_noise_power * (float(total_band_bins) / float(unmasked_bins))
    else:
        noise_power = raw_noise_power

    # Estimate hidden noise inside harmonic lobes so pure-noise floor doesn't inflate THD
    if unmasked_bins > 0 and harmonics_dbc:
        noise_per_bin = raw_noise_power / float(unmasked_bins)
        harm_lobe_noise = noise_per_bin * (2 * hw + 1) * len(harmonics_dbc)
        harm_power_net = max(harm_power_total - harm_lobe_noise, EPS_POWER)
    else:
        harm_power_net = max(harm_power_total, EPS_POWER)

    # Total distortion + noise in band (excluding only fundamental lobe)
    dist_plus_noise_power = max(harm_power_net + noise_power, EPS_POWER)

    thd_ratio = np.sqrt(harm_power_net / max(fund_power, EPS_POWER))
    thd_db = float(20.0 * np.log10(max(thd_ratio, 1e-12)))
    thd_percent = float(thd_ratio * 100.0)

    thd_n_ratio = np.sqrt(dist_plus_noise_power / max(fund_power, EPS_POWER))
    thd_n_db = float(20.0 * np.log10(max(thd_n_ratio, 1e-12)))
    thd_n_percent = float(thd_n_ratio * 100.0)

    snr_db = float(10.0 * np.log10(max(fund_power, EPS_POWER) / max(noise_power, EPS_POWER)))
    sinad_db = float(10.0 * np.log10(max(fund_power, EPS_POWER) / dist_plus_noise_power))
    enob = float((sinad_db - 1.76) / 6.02)
    noise_floor_dbfs = float(10.0 * np.log10(max(noise_power, EPS_POWER))) + calibration_offset_db

    # Out-of-band noise measurement when Nyquist exceeds audio band
    if oob_band_hz is None and nyquist > 26000.0:
        oob_band_hz = (24000.0, min(nyquist * 0.95, 180000.0))

    oob_noise_dbfs: float | None = None
    oob_peak_dbfs: float | None = None
    oob_peak_hz: float | None = None
    if oob_band_hz is not None and oob_band_hz[1] > oob_band_hz[0] and oob_band_hz[0] < nyquist:
        oob_hi = min(oob_band_hz[1], nyquist * 0.98)
        oob_mask = (spec.freqs >= oob_band_hz[0]) & (spec.freqs <= oob_hi)
        if np.any(oob_mask):
            oob_power = float(np.sum(spec.power_rms[oob_mask]))
            oob_noise_dbfs = round(
                float(10.0 * np.log10(max(oob_power, EPS_POWER))) + calibration_offset_db,
                2,
            )
            oob_idxs = np.flatnonzero(oob_mask)
            oob_peak_bin = int(oob_idxs[int(np.argmax(spec.mag_linear[oob_idxs]))])
            p_hz, _, _ = interpolate_peak(spec.freqs, spec.mag_linear, oob_peak_bin)
            p_pow = integrate_lobe_power(spec.power_rms, oob_peak_bin, hw)
            oob_peak_hz = round(p_hz, 2)
            oob_peak_dbfs = round(power_to_dbfs_sine(p_pow) + calibration_offset_db, 2)

    # Detect non-harmonic spurs using Welch-averaged log2(f) NTF-detrended PSD + Q-factor check
    spurs = detect_spurs_welch_channel(
        sig,
        sample_rate=sample_rate,
        channel=channel,
        fundamental_hz=fund_hz,
        max_harmonics=max_harmonics,
        band_hz=(band_lo, min(nyquist * 0.98, oob_band_hz[1] if oob_band_hz else band_hi)),
        prominence_db=12.0,
        min_level_dbfs=-135.0,
        top_n=8,
        window=window,
    )

    anomalies: list[Anomaly] = []
    if not skip_pcm_clip_check:
        clipped_n, _ = detect_digital_clipping(sig)
        if clipped_n > 0:
            anomalies.append(
                Anomaly(
                    kind="clip",
                    severity="critical",
                    level_db=round(peak_dbfs, 2),
                    channel=channel,
                    details=(
                        f"Hard digital clipping detected on ch{channel} "
                        f"({clipped_n} samples, peak={peak_dbfs:.2f} dBFS)"
                    ),
                )
            )
    if abs(dc_linear) > 0.01:
        anomalies.append(
            Anomaly(
                kind="dc_offset",
                severity="warn",
                level_db=round(dc_dbfs, 2),
                channel=channel,
                details=f"Elevated DC offset on ch{channel}: {dc_linear:+.5f} ({dc_dbfs:.1f} dBFS)",
            )
        )
    if not skip_pcm_clip_check and oob_noise_dbfs is not None and oob_noise_dbfs > -35.0:
        anomalies.append(
            Anomaly(
                kind="high_oob_noise",
                severity="warn",
                frequency_hz=oob_peak_hz,
                level_db=oob_noise_dbfs,
                channel=channel,
                details=(
                    f"High out-of-band noise on ch{channel}: {oob_noise_dbfs:.2f} dBFS "
                    f"(peak {oob_peak_dbfs} dBFS @ {oob_peak_hz} Hz)"
                ),
            )
        )
    for sp in spurs:
        sev = "critical" if sp.level_dbfs > -70.0 else ("warn" if sp.level_dbfs > -105.0 else "info")
        anomalies.append(
            Anomaly(
                kind=sp.kind,
                severity=sev,
                frequency_hz=sp.frequency_hz,
                level_db=sp.level_dbfs,
                channel=channel,
                details=(
                    f"{sp.kind} at {sp.frequency_hz:.2f} Hz on ch{channel}: "
                    f"{sp.level_dbfs:.2f} dBFS (+{sp.prominence_db:.1f} dB over NTF, Q={sp.q_factor:.0f})"
                ),
            )
        )

    metrics = {
        "channel": channel,
        "fundamental_hz": round(fund_hz, 4),
        "fundamental_dbfs": round(fund_dbfs, 3),
        "rms_dbfs": round(rms_dbfs, 3),
        "peak_dbfs": round(peak_dbfs, 3),
        "dc_offset_linear": round(dc_linear, 6),
        "dc_offset_dbfs": round(dc_dbfs, 2),
        "thd_db": round(thd_db, 2),
        "thd_percent": round(thd_percent, 6),
        "thd_n_db": round(thd_n_db, 2),
        "thd_n_percent": round(thd_n_percent, 6),
        "snr_db": round(snr_db, 2),
        "sinad_db": round(sinad_db, 2),
        "enob": round(enob, 2),
        "noise_floor_dbfs": round(noise_floor_dbfs, 2),
        "harmonics_dbc": harmonics_dbc,
        "oob_noise_dbfs": oob_noise_dbfs,
        "oob_peak_dbfs": oob_peak_dbfs,
        "oob_peak_hz": oob_peak_hz,
        "spur_count": len(spurs),
    }
    return metrics, anomalies


def measure_sine_metrics(
    signal: np.ndarray,
    sample_rate: float,
    expected_freq_hz: float | None = None,
    audio_band_hz: tuple[float, float] = (20.0, 20000.0),
    oob_band_hz: tuple[float, float] | None = None,
    max_harmonics: int = 10,
    window: str = "bh7",
    calibration_offset_db: float = 0.0,
    skip_pcm_clip_check: bool = False,
) -> dict[str, Any]:
    """Measure THD, THD+N, SNR, SINAD, ENOB, harmonics, and OOB noise across channels."""
    arr = ensure_2d(signal)
    auto_1bit = skip_pcm_clip_check or is_1bit_bipolar_dsd(arr, sample_rate)
    per_channel: list[dict[str, Any]] = []
    all_anomalies: list[Anomaly] = []

    for ch in range(arr.shape[1]):
        ch_metrics, ch_anoms = _measure_sine_single_channel(
            arr[:, ch],
            sample_rate=sample_rate,
            channel=ch,
            expected_freq_hz=expected_freq_hz,
            audio_band_hz=audio_band_hz,
            oob_band_hz=oob_band_hz,
            max_harmonics=max_harmonics,
            window=window,
            calibration_offset_db=calibration_offset_db,
            skip_pcm_clip_check=auto_1bit,
        )
        per_channel.append(ch_metrics)
        all_anomalies.extend(ch_anoms)

    # Worst-case channel summary for quick pass/fail decisions
    worst_sinad = min(c["sinad_db"] for c in per_channel)
    worst_thd_db = max(c["thd_db"] for c in per_channel)
    worst_thd_n_db = max(c["thd_n_db"] for c in per_channel)
    worst_snr = min(c["snr_db"] for c in per_channel)
    worst_enob = min(c["enob"] for c in per_channel)

    summary = {
        "window": window,
        "channels": arr.shape[1],
        "duration_s": round(arr.shape[0] / float(sample_rate), 4),
        "fundamental_hz": per_channel[0]["fundamental_hz"],
        "fundamental_dbfs": per_channel[0]["fundamental_dbfs"],
        "thd_db": worst_thd_db,
        "thd_n_db": worst_thd_n_db,
        "snr_db": worst_snr,
        "sinad_db": worst_sinad,
        "enob": worst_enob,
        "oob_noise_dbfs": max(
            (c["oob_noise_dbfs"] for c in per_channel if c["oob_noise_dbfs"] is not None),
            default=None,
        ),
        "per_channel": per_channel,
    }
    return {"metrics": summary, "anomalies": all_anomalies}


def measure_modulator_metrics(
    signal: np.ndarray,
    sample_rate: float,
    expected_freq_hz: float | None = 997.0,
    audio_band_hz: tuple[float, float] = (20.0, 20000.0),
    oob_bands_hz: list[tuple[float, float]] | None = None,
    window: str = "bh7",
    calibration_offset_db: float = 0.0,
    detected_encoding: str = "pcm",
) -> dict[str, Any]:
    """Analyze Sigma-Delta Modulator (SDM) performance: in-band SINAD + ultrasonic shaping + DSD stability + idle tones."""
    arr = ensure_2d(signal)
    nyquist = sample_rate * 0.5
    is_1bit_dsd = (
        detected_encoding in ("dop", "dsf", "dff", "dsd_u32", "dsd_u32_be", "dsd_u32_le")
        or is_1bit_bipolar_dsd(arr, sample_rate)
    )
    if oob_bands_hz is None:
        default_edges = [20000.0, 40000.0, 80000.0, 160000.0, 384000.0, 1500000.0]
        oob_bands_hz = []
        for lo, hi in zip(default_edges[:-1], default_edges[1:], strict=True):
            if lo < nyquist * 0.95:
                oob_bands_hz.append((lo, min(hi, nyquist * 0.98)))

    # Inside measure_modulator, disable raw PCM clipping check on 1-bit {-1, +1} DSD bitstreams
    sine_res = measure_sine_metrics(
        arr,
        sample_rate=sample_rate,
        expected_freq_hz=expected_freq_hz,
        audio_band_hz=audio_band_hz,
        oob_band_hz=(oob_bands_hz[0][0], oob_bands_hz[-1][1]) if oob_bands_hz else None,
        window=window,
        calibration_offset_db=calibration_offset_db,
        skip_pcm_clip_check=True,
    )
    anomalies: list[Anomaly] = list(sine_res["anomalies"])

    # Genuine 1-bit Sigma-Delta modulator stability evaluation
    dsd_stability: dict[str, Any] | None = None
    if is_1bit_dsd:
        dsd_stability = compute_dsd_stability_metrics(arr, int(round(sample_rate)), demod_cutoff_hz=30000.0)
        max_run = int(dsd_stability["max_identical_bit_run"])
        if max_run >= 32:
            anomalies.append(
                Anomaly(
                    kind="modulator_rail_latch",
                    severity="critical",
                    details=(
                        f"1-bit SDM rail latch detected: max_identical_bit_run={max_run} (>= 32). "
                        "Modulator instability / saturation."
                    ),
                )
            )
        elif max_run >= 20:
            anomalies.append(
                Anomaly(
                    kind="modulator_long_run",
                    severity="warn",
                    details=f"Elevated 1-bit identical run length: max_identical_bit_run={max_run} (norm <= 14)",
                )
            )
        if dsd_stability["max_modulation_index_64"] > 0.92:
            anomalies.append(
                Anomaly(
                    kind="modulator_overload",
                    severity="critical" if dsd_stability["max_modulation_index_64"] > 0.97 else "warn",
                    details=(
                        f"High 64-tap modulation index: {dsd_stability['max_modulation_index_64']:.3f}"
                    ),
                )
            )
        if dsd_stability["transition_density_min"] < 0.05 or dsd_stability["transition_density_max"] > 0.98:
            anomalies.append(
                Anomaly(
                    kind="modulator_entropy_collapse",
                    severity="warn",
                    details=(
                        f"Abnormal 1-bit transition density: min={dsd_stability['transition_density_min']:.3f}, "
                        f"max={dsd_stability['transition_density_max']:.3f}"
                    ),
                )
            )
        if dsd_stability["demodulated_true_peak_dbtp"] > 0.5:
            anomalies.append(
                Anomaly(
                    kind="clip",
                    severity="critical",
                    level_db=dsd_stability["demodulated_true_peak_dbtp"],
                    details=(
                        f"Demodulated audio-band True Peak exceeds +0.5 dBTP: "
                        f"{dsd_stability['demodulated_true_peak_dbtp']:+.2f} dBTP"
                    ),
                )
            )

    # Compute multi-band out-of-band noise density & shaping slope
    band_profiles: list[dict[str, Any]] = []
    shaping_slopes: list[float] = []

    for ch in range(arr.shape[1]):
        spec = compute_rfft_spectrum(arr[:, ch], sample_rate, window=window, remove_dc=True)
        ch_bands: list[dict[str, Any]] = []
        band_centers_log2: list[float] = []
        band_psd_db: list[float] = []

        for lo, hi in oob_bands_hz:
            if hi <= lo:
                continue
            mask = (spec.freqs >= lo) & (spec.freqs <= hi)
            if not np.any(mask):
                continue
            band_pow = float(np.sum(spec.power_rms[mask]))
            band_db = float(10.0 * np.log10(max(band_pow, EPS_POWER))) + calibration_offset_db
            bw_hz = hi - lo
            psd_db_per_hz = float(10.0 * np.log10(max(band_pow / bw_hz, EPS_POWER)))
            ch_bands.append(
                {
                    "band_hz": [round(lo, 1), round(hi, 1)],
                    "integrated_noise_dbfs": round(band_db, 2),
                    "psd_dbfs_per_hz": round(psd_db_per_hz, 2),
                }
            )
            # Fit shaping slope across the ultrasonic NTF ramp (up to 160 kHz where shaping climbs)
            if hi <= 200000.0:
                band_centers_log2.append(float(np.log2(np.sqrt(lo * hi))))
                band_psd_db.append(psd_db_per_hz)

        slope_db_per_oct: float | None = None
        if len(band_centers_log2) >= 2:
            coeffs = np.polyfit(np.array(band_centers_log2), np.array(band_psd_db), 1)
            slope_db_per_oct = round(float(coeffs[0]), 2)
            shaping_slopes.append(slope_db_per_oct)

        # Idle-tone & HF-needle scan using Welch-averaged log-f NTF-detrended detector
        fund_hz = sine_res["metrics"]["per_channel"][ch]["fundamental_hz"]
        hf_spurs = detect_spurs_welch_channel(
            arr[:, ch],
            sample_rate=sample_rate,
            channel=ch,
            fundamental_hz=fund_hz,
            max_harmonics=10,
            band_hz=(20.0, nyquist * 0.98),
            prominence_db=12.0,
            min_level_dbfs=-130.0,
            top_n=10,
            window=window,
        )
        band_profiles.append(
            {
                "channel": ch,
                "oob_bands": ch_bands,
                "noise_shaping_slope_db_per_oct": slope_db_per_oct,
                "idle_tone_count": len(hf_spurs),
                "worst_idle_tone_dbfs": hf_spurs[0].level_dbfs if hf_spurs else None,
                "worst_idle_tone_hz": hf_spurs[0].frequency_hz if hf_spurs else None,
            }
        )

    metrics = dict(sine_res["metrics"])
    metrics["modulator"] = {
        "nyquist_hz": round(nyquist, 1),
        "is_1bit_dsd": is_1bit_dsd,
        "detected_encoding": detected_encoding if not is_1bit_dsd or detected_encoding != "pcm" else "dsd_1bit",
        "noise_shaping_slope_db_per_oct": (
            round(float(np.mean(shaping_slopes)), 2) if shaping_slopes else None
        ),
        "dsd_stability": dsd_stability,
        "per_channel_oob": band_profiles,
    }
    return {"metrics": metrics, "anomalies": anomalies}


def measure_imd(
    signal: np.ndarray,
    sample_rate: float,
    mode: str = "ccif",
    f1_hz: float | None = None,
    f2_hz: float | None = None,
    window: str = "bh7",
    calibration_offset_db: float = 0.0,
) -> dict[str, Any]:
    """Measure CCIF (19+20 kHz) or SMPTE (60 Hz + 7 kHz) Intermodulation Distortion."""
    arr = ensure_2d(signal)
    mode_norm = mode.lower().strip()
    if mode_norm not in ("ccif", "smpte"):
        raise ValueError(f"Unsupported IMD mode '{mode}'. Use 'ccif' or 'smpte'.")

    if mode_norm == "ccif":
        target_f1 = f1_hz if f1_hz is not None else 19000.0
        target_f2 = f2_hz if f2_hz is not None else 20000.0
    else:
        target_f1 = f1_hz if f1_hz is not None else 60.0
        target_f2 = f2_hz if f2_hz is not None else 7000.0

    nyquist = sample_rate * 0.5
    if max(target_f1, target_f2) >= nyquist * 0.98:
        raise ValueError(
            f"IMD tones ({target_f1}, {target_f2} Hz) exceed usable Nyquist ({nyquist:.1f} Hz)"
        )

    per_channel: list[dict[str, Any]] = []
    anomalies: list[Anomaly] = []

    for ch in range(arr.shape[1]):
        spec = compute_rfft_spectrum(arr[:, ch], sample_rate, window=window, remove_dc=True)
        hw = spec.window.main_lobe_half_width
        n_bins = spec.freqs.shape[0]

        def measure_tone_near(
            target_hz: float,
            span_hz: float,
            _spec: SpectrumResult = spec,
            _hw: int = hw,
        ) -> tuple[float, float]:
            b = _find_peak_bin_in_range(
                _spec,
                max(_spec.df_hz * (_hw + 1), target_hz - span_hz),
                min(nyquist * 0.99, target_hz + span_hz),
            )
            f_est, _, _ = interpolate_peak(_spec.freqs, _spec.mag_linear, b)
            p_est = integrate_lobe_power(_spec.power_rms, b, _hw)
            return f_est, p_est

        def measure_product(
            target_hz: float,
            _spec: SpectrumResult = spec,
            _hw: int = hw,
            _n_bins: int = n_bins,
        ) -> float:
            if target_hz <= _spec.df_hz * (_hw + 1) or target_hz >= nyquist * 0.99:
                return 0.0
            center = int(round(target_hz / _spec.df_hz))
            lo = max(1, center - 2)
            hi = min(_n_bins - 1, center + 2)
            b = lo + int(np.argmax(_spec.power_rms[lo : hi + 1]))
            return integrate_lobe_power(_spec.power_rms, b, _hw)

        f1_meas, p1 = measure_tone_near(target_f1, max(target_f1 * 0.03, 15.0))
        f2_meas, p2 = measure_tone_near(target_f2, max(target_f2 * 0.03, 15.0))

        products_dbc: dict[str, float] = {}
        if mode_norm == "ccif":
            # Reference amplitude: sum of peak amplitudes A1 + A2 -> equivalent power (sqrt(p1)+sqrt(p2))^2
            ref_power = max((np.sqrt(p1) + np.sqrt(p2)) ** 2, EPS_POWER)
            d2_freq = abs(f2_meas - f1_meas)
            d3_lo_freq = 2.0 * f1_meas - f2_meas
            d3_hi_freq = 2.0 * f2_meas - f1_meas

            p_d2 = measure_product(d2_freq)
            p_d3_lo = measure_product(d3_lo_freq)
            p_d3_hi = measure_product(d3_hi_freq)

            p_imd_total = max(p_d2 + p_d3_lo + p_d3_hi, EPS_POWER)
            imd_d2_db = float(10.0 * np.log10(max(p_d2, EPS_POWER) / ref_power))
            imd_d3_db = float(10.0 * np.log10(max(p_d3_lo + p_d3_hi, EPS_POWER) / ref_power))
            imd_total_db = float(10.0 * np.log10(p_imd_total / ref_power))
            imd_pct = float(np.sqrt(p_imd_total / ref_power) * 100.0)

            products_dbc = {
                f"f2-f1 ({round(d2_freq, 1)}Hz)": round(imd_d2_db, 2),
                f"2f1-f2 ({round(d3_lo_freq, 1)}Hz)": round(
                    float(10.0 * np.log10(max(p_d3_lo, EPS_POWER) / ref_power)), 2
                ),
                f"2f2-f1 ({round(d3_hi_freq, 1)}Hz)": round(
                    float(10.0 * np.log10(max(p_d3_hi, EPS_POWER) / ref_power)), 2
                ),
            }
            ch_entry = {
                "channel": ch,
                "f1_hz": round(f1_meas, 3),
                "f2_hz": round(f2_meas, 3),
                "f1_dbfs": round(power_to_dbfs_sine(p1) + calibration_offset_db, 2),
                "f2_dbfs": round(power_to_dbfs_sine(p2) + calibration_offset_db, 2),
                "imd_d2_db": round(imd_d2_db, 2),
                "imd_d3_db": round(imd_d3_db, 2),
                "imd_total_db": round(imd_total_db, 2),
                "imd_percent": round(imd_pct, 6),
                "products_dbc": products_dbc,
            }
        else:
            # SMPTE: sidebands around high-frequency tone f2 at f2 +/- k*f1 (k=1..3), referenced to f2
            ref_power = max(p2, EPS_POWER)
            sb_powers = []
            for k in (1, 2, 3):
                for sign, label in ((-1, "-"), (1, "+")):
                    freq = f2_meas + sign * k * f1_meas
                    pk = measure_product(freq)
                    sb_powers.append(pk)
                    products_dbc[f"f2{label}{k}f1 ({round(freq, 1)}Hz)"] = round(
                        float(10.0 * np.log10(max(pk, EPS_POWER) / ref_power)), 2
                    )
            p_imd_total = max(float(sum(sb_powers)), EPS_POWER)
            imd_total_db = float(10.0 * np.log10(p_imd_total / ref_power))
            imd_pct = float(np.sqrt(p_imd_total / ref_power) * 100.0)
            ch_entry = {
                "channel": ch,
                "f1_hz": round(f1_meas, 3),
                "f2_hz": round(f2_meas, 3),
                "f1_dbfs": round(power_to_dbfs_sine(p1) + calibration_offset_db, 2),
                "f2_dbfs": round(power_to_dbfs_sine(p2) + calibration_offset_db, 2),
                "imd_total_db": round(imd_total_db, 2),
                "imd_percent": round(imd_pct, 6),
                "products_dbc": products_dbc,
            }

        if imd_total_db > -70.0:
            anomalies.append(
                Anomaly(
                    kind="high_imd",
                    severity="critical" if imd_total_db > -50.0 else "warn",
                    level_db=round(imd_total_db, 2),
                    channel=ch,
                    details=(
                        f"Elevated {mode_norm.upper()} IMD on ch{ch}: "
                        f"{imd_total_db:.2f} dB ({imd_pct:.4f}%)"
                    ),
                )
            )
        per_channel.append(ch_entry)

    worst_imd_db = max(c["imd_total_db"] for c in per_channel)
    worst_imd_pct = max(c["imd_percent"] for c in per_channel)

    return {
        "metrics": {
            "mode": mode_norm,
            "window": window,
            "imd_total_db": worst_imd_db,
            "imd_percent": worst_imd_pct,
            "per_channel": per_channel,
        },
        "anomalies": anomalies,
    }
