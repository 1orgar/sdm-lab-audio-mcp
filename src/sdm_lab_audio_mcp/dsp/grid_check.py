"""44.1 kHz / 48 kHz sample-rate grid verification, pitch-shift & imaging/aliasing checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from sdm_lab_audio_mcp.dsp.windowing import (
    compute_rfft_spectrum,
    ensure_2d,
    integrate_lobe_power,
    interpolate_peak,
    power_to_dbfs_sine,
)
from sdm_lab_audio_mcp.models import Anomaly

RATIO_48_OVER_44K1 = 48000.0 / 44100.0  # ~1.088435374 (+8.844%, +146.7 cents)
RATIO_44K1_OVER_48 = 44100.0 / 48000.0  # 0.91875 (-8.125%, -146.7 cents)


def _diagnose_ratio(ratio: float, tolerance_ppm: float) -> tuple[str, bool]:
    ppm = abs(ratio - 1.0) * 1e6
    if ppm <= tolerance_ppm:
        return "exact_match", True
    if abs(ratio - RATIO_48_OVER_44K1) < 0.008:
        return "grid_44k1_played_as_48k", False
    if abs(ratio - RATIO_44K1_OVER_48) < 0.008:
        return "grid_48k_played_as_44k1", False
    if abs(ratio - 2.0) < 0.015:
        return "octave_2x_mismatch", False
    if abs(ratio - 0.5) < 0.008:
        return "octave_0_5x_mismatch", False
    if ppm <= 2500.0:
        return "clock_drift", False
    return "unexpected_pitch_shift", False


def verify_sample_rate_grid(
    signal: np.ndarray,
    sample_rate: float,
    expected_freq_hz: float,
    source_grid_hz: float | None = None,
    tolerance_ppm: float = 150.0,
    check_aliasing: bool = True,
    image_limit_dbc: float = -80.0,
    window: str = "bh7",
) -> dict[str, Any]:
    """Verify that the measured tone matches the expected 44.1/48 kHz grid without pitch shift or imaging.

    When capturing at a higher rate (e.g. 192 kHz on E1DA Cosmos ADC) while playing a 44.1 kHz
    or 48 kHz source, also inspects mirror/imaging frequencies (fs_src +/- f_meas).
    """
    arr = ensure_2d(signal)
    nyquist = sample_rate * 0.5
    if expected_freq_hz <= 0 or expected_freq_hz >= nyquist:
        raise ValueError(
            f"expected_freq_hz={expected_freq_hz} must be within (0, {nyquist}) Hz"
        )

    per_channel: list[dict[str, Any]] = []
    anomalies: list[Anomaly] = []
    all_passed = True

    # Search wide enough to catch both 44.1<->48 (+/-9%) and 0.5x/2x octave errors!
    search_lo = max(20.0, expected_freq_hz * 0.45)
    search_hi = min(nyquist * 0.98, expected_freq_hz * 2.15)

    for ch in range(arr.shape[1]):
        spec = compute_rfft_spectrum(arr[:, ch], sample_rate, window=window, remove_dc=True)
        hw = spec.window.main_lobe_half_width
        n_bins = spec.freqs.shape[0]

        mask = (spec.freqs >= search_lo) & (spec.freqs <= search_hi)
        idxs = np.flatnonzero(mask)
        if idxs.size == 0:
            raise ValueError("Search band contains no FFT bins")

        peak_bin = int(idxs[int(np.argmax(spec.power_rms[idxs]))])
        meas_hz, _, _ = interpolate_peak(spec.freqs, spec.mag_linear, peak_bin, log_interp=True)
        fund_power = integrate_lobe_power(spec.power_rms, peak_bin, hw)
        fund_dbfs = power_to_dbfs_sine(fund_power)

        ratio = meas_hz / expected_freq_hz
        ppm_error = (ratio - 1.0) * 1e6
        cents_error = 1200.0 * float(np.log2(max(ratio, 1e-12)))
        diagnosis, grid_ok = _diagnose_ratio(ratio, tolerance_ppm)

        if not grid_ok:
            all_passed = False
            anomalies.append(
                Anomaly(
                    kind="grid_mismatch",
                    severity="critical",
                    frequency_hz=round(meas_hz, 3),
                    level_db=round(fund_dbfs, 2),
                    channel=ch,
                    details=(
                        f"Grid mismatch ({diagnosis}) on ch{ch}: expected {expected_freq_hz:.2f} Hz, "
                        f"measured {meas_hz:.3f} Hz ({ppm_error:+.1f} ppm, {cents_error:+.2f} cents)"
                    ),
                )
            )

        # Imaging / aliasing check around base source grid rates (44.1 kHz / 48 kHz)
        images_found: list[dict[str, Any]] = []
        worst_image_dbc: float | None = None
        if check_aliasing:
            grids_to_check: list[float] = []
            if source_grid_hz is not None and source_grid_hz > 0:
                grids_to_check.append(float(source_grid_hz))
            else:
                if nyquist > 24000.0:
                    grids_to_check.extend([44100.0, 48000.0])
                else:
                    # Also check foldback inside current Nyquist (e.g. fs - f_expected)
                    grids_to_check.append(float(sample_rate))

            checked_freqs: set[int] = set()
            for g in grids_to_check:
                candidate_images = [
                    ("lower_image", g - meas_hz),
                    ("upper_image", g + meas_hz),
                ]
                for img_label, img_hz in candidate_images:
                    if img_hz <= max(20.0, spec.df_hz * (hw + 2)) or img_hz >= nyquist * 0.98:
                        continue
                    # Avoid colliding with fundamental or its 2nd/3rd harmonic
                    if any(abs(img_hz - k * meas_hz) < max(20.0, spec.df_hz * (hw * 2)) for k in (1, 2, 3)):
                        continue
                    key = int(round(img_hz))
                    if key in checked_freqs:
                        continue
                    checked_freqs.add(key)

                    c_bin = int(round(img_hz / spec.df_hz))
                    lo = max(1, c_bin - 3)
                    hi = min(n_bins - 1, c_bin + 3)
                    b = lo + int(np.argmax(spec.power_rms[lo : hi + 1]))
                    p_img = integrate_lobe_power(spec.power_rms, b, hw)
                    img_dbc = float(10.0 * np.log10(max(p_img, 1e-24) / max(fund_power, 1e-24)))

                    # Compare against local noise floor nearby to ensure it's an actual tonal image
                    local_lo = max(1, b - hw * 5)
                    local_hi = min(n_bins - 1, b + hw * 5)
                    bg_bins = np.concatenate(
                        [
                            spec.mag_db[local_lo : max(local_lo, b - hw - 1)],
                            spec.mag_db[min(local_hi, b + hw + 2) : local_hi + 1],
                        ]
                    )
                    local_floor_db = float(np.median(bg_bins)) if bg_bins.size > 4 else -160.0
                    prominence = float(spec.mag_db[b] - local_floor_db)

                    if img_dbc > image_limit_dbc and prominence >= 10.0:
                        all_passed = False
                        f_img_meas, _, _ = interpolate_peak(spec.freqs, spec.mag_linear, b)
                        entry = {
                            "grid_hz": g,
                            "type": img_label,
                            "frequency_hz": round(f_img_meas, 2),
                            "level_dbc": round(img_dbc, 2),
                            "prominence_db": round(prominence, 1),
                        }
                        images_found.append(entry)
                        if worst_image_dbc is None or img_dbc > worst_image_dbc:
                            worst_image_dbc = round(img_dbc, 2)
                        anomalies.append(
                            Anomaly(
                                kind="aliasing_image",
                                severity="critical" if img_dbc > -60.0 else "warn",
                                frequency_hz=round(f_img_meas, 2),
                                level_db=round(img_dbc, 2),
                                channel=ch,
                                details=(
                                    f"Aliasing/imaging component ({img_label} of {g:.0f} Hz grid) "
                                    f"at {f_img_meas:.1f} Hz on ch{ch}: {img_dbc:.1f} dBc "
                                    f"(+{prominence:.1f} dB over local floor)"
                                ),
                            )
                        )

        per_channel.append(
            {
                "channel": ch,
                "expected_freq_hz": round(expected_freq_hz, 4),
                "measured_freq_hz": round(meas_hz, 4),
                "fundamental_dbfs": round(fund_dbfs, 2),
                "ratio": round(ratio, 7),
                "ppm_error": round(ppm_error, 2),
                "cents_error": round(cents_error, 3),
                "diagnosis": diagnosis,
                "grid_ok": grid_ok,
                "imaging_count": len(images_found),
                "worst_image_dbc": worst_image_dbc,
                "images": images_found[:10],
            }
        )

    primary = per_channel[0]
    return {
        "metrics": {
            "grid_passed": all_passed,
            "diagnosis": primary["diagnosis"],
            "expected_freq_hz": primary["expected_freq_hz"],
            "measured_freq_hz": primary["measured_freq_hz"],
            "ppm_error": primary["ppm_error"],
            "cents_error": primary["cents_error"],
            "imaging_detected": any(c["imaging_count"] > 0 for c in per_channel),
            "per_channel": per_channel,
        },
        "anomalies": anomalies,
    }
