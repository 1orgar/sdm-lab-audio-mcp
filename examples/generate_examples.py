"""Generate reproducible visual showcase plots in examples/output/ (no external hardware required).

Run with:
    uv run python examples/generate_examples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, firwin, resample_poly, sosfilt

from sdm_lab_audio_mcp.audio.generator import (
    generate_log_sweep,
    generate_multitone,
    generate_sine,
)
from sdm_lab_audio_mcp.dsp.freq_response import measure_log_sweep_response
from sdm_lab_audio_mcp.dsp.glitches import detect_glitches
from sdm_lab_audio_mcp.dsp.plots import (
    render_3d_spectrogram_png,
    render_analysis_dashboard_png,
    render_freq_response_plot_png,
    render_glitch_cards_png,
    render_spectrum_overlay_png,
    render_thd_plot_png,
)
from sdm_lab_audio_mcp.dsp.spectrogram import (
    compute_spectrogram_data,
    render_multi_probe_spectrogram_png,
)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 1. Multi-Probe Stacked Chain Spectrograms (48k -> DSP LPF -> 192k SDM)
    # ------------------------------------------------------------------
    sr1 = 48000
    dur = 1.2
    sig1 = 0.5 * generate_log_sweep(dur, sr1, 60.0, 18000.0, amplitude_dbfs=-6.0, channels=2)
    sig1 += 0.5 * generate_sine(997.0, dur, sr1, amplitude_dbfs=-6.0, channels=2)

    sos_lpf = butter(4, 8000.0, btype="low", fs=sr1, output="sos")
    sig2 = sosfilt(sos_lpf, sig1, axis=0) * (10.0 ** (-1.5 / 20.0))

    sr3 = 192000
    taps = firwin(2 * 16 * 4 + 1, cutoff=1.0 / 4.0, window=("kaiser", 12.0))
    up3 = resample_poly(sig1, 4, 1, axis=0, window=taps)
    n3 = up3.shape[0]
    t3 = np.arange(n3, dtype=np.float64) / float(sr3)
    w = rng.normal(0.0, 0.0022, size=n3 + 2)
    shaped = w[2:] - 2.0 * w[1:-1] + w[:-2]
    idle = (10.0 ** (-58.0 / 20.0)) * np.sin(2.0 * np.pi * 37500.0 * t3)
    sig3 = up3 + (shaped + idle)[:, np.newaxis]

    chain_specs = [
        ("source_coreaudio", "source_output", compute_spectrogram_data(sig1, sr1, n_fft=2048)[0]),
        ("dsp_lpf_8khz", "dsp_stage", compute_spectrogram_data(sig2, sr1, n_fft=2048)[0]),
        ("dac_sdm_192k", "render_device", compute_spectrogram_data(sig3, sr3, n_fft=4096)[0]),
    ]
    render_multi_probe_spectrogram_png(
        chain_specs,
        output_png=out_dir / "01_multi_probe_chain_spectrograms.png",
        suptitle="3-Stage Audio Chain: CoreAudio Source -> 8 kHz DSP Filter -> 192 kHz SDM Output",
        freq_scale="log",
        db_range=(-140.0, 0.0),
        tool_name="render_chain_spectrograms",
    )

    # ------------------------------------------------------------------
    # 2. 3-Panel THD, Harmonics & Cumulative Integrated Noise Plot
    # ------------------------------------------------------------------
    sig_thd = (
        generate_sine(997.0, 1.0, sr3, amplitude_dbfs=-1.0, channels=2)
        + generate_sine(1994.0, 1.0, sr3, amplitude_dbfs=-66.0, channels=2)
        + generate_sine(2991.0, 1.0, sr3, amplitude_dbfs=-73.0, channels=2)
    )
    w_thd = rng.normal(0.0, 0.0020, size=sig_thd.shape[0] + 2)
    shaped_thd = w_thd[2:] - 2.0 * w_thd[1:-1] + w_thd[:-2]
    t_thd = np.arange(sig_thd.shape[0], dtype=np.float64) / float(sr3)
    sig_thd += (shaped_thd + (10.0 ** (-72.0 / 20.0)) * np.sin(2.0 * np.pi * 41200.0 * t_thd))[:, np.newaxis]
    _, thd_res = render_thd_plot_png(
        sig_thd,
        sample_rate=sr3,
        output_png=out_dir / "02_thd_harmonics_analysis.png",
        title="997 Hz Sine THD, Harmonics & Noise-Shaping Analysis (192 kHz)",
        expected_freq_hz=997.0,
        tool_name="render_thd_plot",
    )

    # ------------------------------------------------------------------
    # 3. 3D Waterfall / Surface Spectrogram
    # ------------------------------------------------------------------
    sp_3d = compute_spectrogram_data(sig3, sr3, n_fft=4096, window="bh7")[0]
    render_3d_spectrogram_png(
        sp_3d,
        output_png=out_dir / "03_3d_waterfall_spectrogram.png",
        title="3D Waterfall Spectrogram — 192 kHz SDM Sweep + 37.5 kHz Idle Tone",
        freq_scale="log",
        db_range=(-140.0, 0.0),
        elev=30.0,
        azim=-52.0,
        tool_name="render_3d_spectrogram",
    )

    # ------------------------------------------------------------------
    # 4. Log-Sweep Frequency Response Bode Plot (20 / 40 / 80 kHz checkpoints)
    # ------------------------------------------------------------------
    sweep_192 = generate_log_sweep(2.0, sr3, f_start_hz=20.0, f_end_hz=90000.0, amplitude_dbfs=-3.0, channels=2)
    sos_dac = butter(4, 28000.0, btype="low", fs=sr3, output="sos")
    delay_n = int(round(0.012 * sr3))
    meas_sweep = np.zeros((sweep_192.shape[0] + delay_n, 2), dtype=np.float64)
    meas_sweep[delay_n:] = sosfilt(sos_dac, sweep_192, axis=0)
    fr_res = measure_log_sweep_response(
        meas_sweep,
        sample_rate=sr3,
        f_start_hz=20.0,
        f_end_hz=90000.0,
        sweep_duration_s=2.0,
        checkpoints_hz=[20.0, 100.0, 1000.0, 10000.0, 20000.0, 24000.0, 40000.0, 80000.0],
    )
    render_freq_response_plot_png(
        fr_res["plot_data"],
        output_png=out_dir / "04_frequency_response_bode.png",
        title="Log-Sweep Frequency Response (28 kHz 4th-Order Reconstruction Filter)",
        tool_name="measure_frequency_response",
    )

    # ------------------------------------------------------------------
    # 5. Multi-Probe 1D Welch PSD Overlay + Passband Flatness Inset
    # ------------------------------------------------------------------
    mt_48 = generate_multitone(
        [40.0, 120.0, 440.0, 997.0, 2500.0, 6000.0, 12000.0, 18000.0],
        duration_s=1.5,
        sample_rate=sr1,
        amplitude_dbfs=-6.0,
        channels=2,
    )
    mt_192_clean = resample_poly(mt_48, 4, 1, axis=0, window=taps)
    w_ov = rng.normal(0.0, 0.0018, size=mt_192_clean.shape[0] + 2)
    mt_192_sdm = mt_192_clean + (w_ov[2:] - 2.0 * w_ov[1:-1] + w_ov[:-2])[:, np.newaxis]
    render_spectrum_overlay_png(
        [
            ("stage1_source (48k)", mt_48, sr1),
            ("stage2_upols_4x (192k)", mt_192_clean, sr3),
            ("stage3_sdm_out (192k)", mt_192_sdm, sr3),
        ],
        output_png=out_dir / "05_spectrum_overlay_welch.png",
        title="Multi-Stage 1D Welch PSD Overlay (48 kHz -> 192 kHz Upsampler -> SDM)",
        unit="dbfs_rt_hz",
        n_fft=32768,
        passband_inset=True,
        tool_name="render_spectrum_overlay",
    )

    # ------------------------------------------------------------------
    # 6. Glitch Zoom Oscillogram Cards (±5 ms L/R + |d2|)
    # ------------------------------------------------------------------
    gl_sig = generate_sine(440.0, 1.5, sr1, amplitude_dbfs=-6.0, channels=2)
    gl_sig[int(0.35 * sr1), 0] += 0.42  # single-sample click
    gl_sig[int(0.75 * sr1) :, 0] *= -1.0  # 180-deg phase discontinuity
    gl_sig[int(1.10 * sr1) : int(1.10 * sr1) + 8, 1] = 1.0  # hard digital clip shelf
    gl_res = detect_glitches(gl_sig, sr1)
    render_glitch_cards_png(
        gl_sig,
        sample_rate=sr1,
        anomalies=gl_res["anomalies"],
        output_png=out_dir / "06_glitch_zoom_cards.png",
        window_ms=5.0,
        tool_name="detect_glitches",
    )

    # ------------------------------------------------------------------
    # 7. SDM Modulator Dashboard
    # ------------------------------------------------------------------
    render_analysis_dashboard_png(
        sig_thd,
        sample_rate=sr3,
        output_png=out_dir / "07_modulator_sdm_dashboard.png",
        plot_type="modulator_dashboard",
        title="192 kHz Sigma-Delta Modulator Diagnostic Dashboard",
        expected_freq_hz=997.0,
        tool_name="render_analysis_dashboard:modulator_dashboard",
    )

    # Save compact JSON sample summary (zero raw arrays!)
    summary_json = {
        "thd_metrics_sample": {
            k: thd_res["metrics"][k]
            for k in ("fundamental_hz", "fundamental_dbfs", "thd_db", "thd_n_db", "snr_db", "sinad_db", "enob", "oob_noise_dbfs")
        },
        "frequency_response_checkpoints": fr_res["metrics"]["deviations_by_freq_hz"],
        "frequency_response_f_minus_3db_hz": fr_res["metrics"]["f_minus_3db_hz"],
        "glitch_microglitch_summary": gl_res["metrics"]["hardware_microglitch_summary"],
    }
    (out_dir / "sample_metrics.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    _ = sf
    print(f"Generated 7 showcase PNG plots and sample_metrics.json in {out_dir}")


if __name__ == "__main__":
    main()
