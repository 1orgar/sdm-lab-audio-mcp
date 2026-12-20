"""Example 3: Full 6-pillar DSP verification suite (offline synthetic run).

Exercises all 6 core testing capabilities:
1. Derivative / glitch / phase-discontinuity / clipping detection
2. Logarithmic sweep frequency-response checkpoints (20 Hz, 20 kHz, 40 kHz, 80 kHz)
3. CCIF (19+20 kHz) & SMPTE (60 Hz + 7 kHz) Intermodulation Distortion
4. SDM modulator ultrasonic noise-shaping & idle-tone spur detection
5. 44.1 / 48 kHz sample-rate grid & aliasing/imaging verification
6. Hardware microglitch & DoP 0x05/0xFA auto-unpack verification

Run with:
    uv run python examples/03_dsp_verification_suite.py
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from sdm_lab_audio_mcp.audio.dsd import detect_and_unpack_dop_int32, pack_dop_int32
from sdm_lab_audio_mcp.audio.generator import (
    generate_997hz,
    generate_ccif_imd,
    generate_log_sweep,
    generate_sine,
    generate_smpte_imd,
)
from sdm_lab_audio_mcp.dsp.freq_response import measure_log_sweep_response
from sdm_lab_audio_mcp.dsp.glitches import detect_glitches
from sdm_lab_audio_mcp.dsp.grid_check import verify_sample_rate_grid
from sdm_lab_audio_mcp.dsp.metrics import measure_imd, measure_modulator_metrics


def main() -> None:
    sr = 192000

    # 1. Derivative / glitch / phase-discontinuity / hard clipping
    sig_gl = generate_sine(440.0, 1.0, 48000, amplitude_dbfs=-6.0, channels=1)
    sig_gl[12000, 0] += 0.35
    sig_gl[24000:, 0] *= -1.0
    gl = detect_glitches(sig_gl, 48000)
    print("[1] Microglitches:", gl["metrics"]["hardware_microglitch_summary"], "max|d2|:", gl["metrics"]["max_abs_d2"])

    # 2. Log-sweep Frequency Response checkpoints
    sweep = generate_log_sweep(2.0, sr, 20.0, 90000.0, amplitude_dbfs=-3.0, channels=1)
    sos = butter(4, 28000.0, btype="low", fs=sr, output="sos")
    fr = measure_log_sweep_response(
        sosfilt(sos, sweep, axis=0),
        sample_rate=sr,
        f_start_hz=20.0,
        f_end_hz=90000.0,
        checkpoints_hz=[20.0, 1000.0, 20000.0, 40000.0, 80000.0],
    )
    print("[2] Log-Sweep FR checkpoints (dB):", fr["metrics"]["deviations_by_freq_hz"])

    # 3. CCIF & SMPTE IMD
    ccif = generate_ccif_imd(1.0, 96000, amplitude_dbfs=-3.0, channels=1)
    ccif_nl = ccif + 0.005 * (ccif**2) + 0.005 * (ccif**3)
    smpte = generate_smpte_imd(1.0, 96000, amplitude_dbfs=-3.0, channels=1)
    print(
        "[3] IMD: CCIF (clean)=",
        measure_imd(ccif, 96000, mode="ccif")["metrics"]["imd_total_db"],
        "dB | CCIF (distorted)=",
        measure_imd(ccif_nl, 96000, mode="ccif")["metrics"]["imd_total_db"],
        "dB | SMPTE (clean)=",
        measure_imd(smpte, 96000, mode="smpte")["metrics"]["imd_total_db"],
        "dB",
    )

    # 4. SDM Modulator noise-shaping + ultrasonic idle tone
    rng = np.random.default_rng(7)
    tone = generate_997hz(1.0, sr, -6.0, 1)[:, 0]
    w = rng.normal(0.0, 0.0025, sr + 2)
    shaped = w[2:] - 2.0 * w[1:-1] + w[:-2]
    t = np.arange(sr, dtype=np.float64) / sr
    sdm = tone + shaped + (10.0 ** (-65.0 / 20.0)) * np.sin(2.0 * np.pi * 37500.0 * t)
    mod = measure_modulator_metrics(sdm, sr, expected_freq_hz=997.0)
    print(
        "[4] SDM Modulator: SINAD=",
        mod["metrics"]["sinad_db"],
        "dB | slope=",
        mod["metrics"]["modulator"]["noise_shaping_slope_db_per_oct"],
        "dB/oct | worst idle tone=",
        mod["metrics"]["modulator"]["per_channel_oob"][0]["worst_idle_tone_hz"],
        "Hz",
    )

    # 5. 44.1 / 48 kHz sample-rate grid verification
    bad_grid = generate_sine(1000.0 * (48000.0 / 44100.0), 1.0, sr, -3.0, 1)
    grid = verify_sample_rate_grid(bad_grid, sr, expected_freq_hz=1000.0)
    print("[5] Grid check:", grid["metrics"]["diagnosis"], f"({grid['metrics']['ppm_error']:+.1f} ppm)")

    # 6. DoP 0x05/0xFA auto-unpacking (176.4 kHz PCM -> 2.8224 MHz DSD64)
    dsd_bits = np.where(np.sin(2.0 * np.pi * 1000.0 * np.arange(16 * 256) / 2822400.0) >= 0, 1.0, -1.0)
    dop_frames = pack_dop_int32(dsd_bits)
    _, eff_sr, is_dop = detect_and_unpack_dop_int32(dop_frames, 176400)
    print(f"[6] DoP auto-detect: is_dop={is_dop}, unpacked_fs={eff_sr} Hz (DSD64)")


if __name__ == "__main__":
    main()
