"""Synthetic DSP ground-truth tests for windowing, metrics, spurs, IMD, grid_check, and glitches."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from sdm_lab_audio_mcp.audio.generator import (
    generate_997hz,
    generate_ccif_imd,
    generate_log_sweep,
    generate_sine,
    generate_smpte_imd,
)
from sdm_lab_audio_mcp.dsp.freq_response import measure_log_sweep_response
from sdm_lab_audio_mcp.dsp.glitches import detect_digital_clipping, detect_glitches
from sdm_lab_audio_mcp.dsp.grid_check import verify_sample_rate_grid
from sdm_lab_audio_mcp.dsp.metrics import (
    measure_imd,
    measure_modulator_metrics,
    measure_sine_metrics,
)
from sdm_lab_audio_mcp.dsp.spurs import detect_spurs
from sdm_lab_audio_mcp.dsp.windowing import (
    blackman_harris_7term,
    compute_rfft_spectrum,
    interpolate_peak,
    make_window,
)


def test_bh7_window_asynchronous_peak_accuracy() -> None:
    """BH7 + log-parabolic interpolation recovers non-coherent sine freq & amplitude accurately."""
    sr = 48000
    n = 65536
    # Deliberately non-coherent fractional bin frequency (asynchronous DAC->ADC clock)
    f_true = 997.371
    amp_dbfs = -1.0
    amp_lin = 10.0 ** (amp_dbfs / 20.0)
    t = np.arange(n, dtype=np.float64) / sr
    x = amp_lin * np.sin(2.0 * np.pi * f_true * t + 0.42)

    w, stats = make_window("bh7", n)
    assert w.shape == (n,)
    assert stats.enbw_bins > 2.5
    assert np.allclose(w, blackman_harris_7term(n))

    spec = compute_rfft_spectrum(x, sr, window="bh7")
    peak_bin = int(np.argmax(spec.mag_linear[1:]) + 1)
    f_est, _, _ = interpolate_peak(spec.freqs, spec.mag_linear, peak_bin, log_interp=True)
    assert abs(f_est - f_true) < 0.01

    res = measure_sine_metrics(x, sr, expected_freq_hz=997.0, window="bh7")
    m = res["metrics"]
    assert abs(m["fundamental_hz"] - f_true) < 0.01
    assert abs(m["fundamental_dbfs"] - amp_dbfs) < 0.02
    assert m["sinad_db"] > 140.0
    assert m["thd_db"] < -140.0


def test_measure_sine_known_thd_and_snr() -> None:
    """Inject known H2 (-60 dBc), H3 (-66 dBc), and white noise; verify THD, SNR, SINAD, ENOB."""
    sr = 48000
    dur = 1.5
    f0 = 997.13  # non-coherent
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr

    a1 = 10.0 ** (-1.0 / 20.0)
    h2_ratio = 10.0 ** (-60.0 / 20.0)
    h3_ratio = 10.0 ** (-66.0 / 20.0)

    rng = np.random.default_rng(1234)
    # Target SNR ~ 80 dB in 20Hz-20kHz band -> total noise across Nyquist (24 kHz)
    fund_rms = a1 / np.sqrt(2.0)
    target_snr_db = 80.0
    inband_noise_rms = fund_rms / (10.0 ** (target_snr_db / 20.0))
    nyquist_scale = np.sqrt((sr * 0.5) / (20000.0 - 20.0))
    noise = rng.normal(0.0, inband_noise_rms * nyquist_scale, size=n)

    x = (
        a1 * np.sin(2.0 * np.pi * f0 * t)
        + (a1 * h2_ratio) * np.sin(2.0 * np.pi * 2.0 * f0 * t + 0.3)
        + (a1 * h3_ratio) * np.sin(2.0 * np.pi * 3.0 * f0 * t + 1.1)
        + noise
    )

    res = measure_sine_metrics(x, sr, expected_freq_hz=997.0)
    m = res["metrics"]
    ch0 = m["per_channel"][0]

    expected_thd_db = 20.0 * np.log10(np.sqrt(h2_ratio**2 + h3_ratio**2))
    assert abs(m["thd_db"] - expected_thd_db) < 0.8
    assert abs(ch0["harmonics_dbc"]["H2"] - (-60.0)) < 0.8
    assert abs(ch0["harmonics_dbc"]["H3"] - (-66.0)) < 1.0
    assert abs(m["snr_db"] - target_snr_db) < 1.5
    # SINAD dominated by THD (~ -59 dB -> SINAD ~ 59 dB)
    assert abs(m["sinad_db"] - (-expected_thd_db)) < 1.0
    assert abs(m["enob"] - ((m["sinad_db"] - 1.76) / 6.02)) < 0.05


def test_measure_modulator_noise_shaping_and_idle_tone() -> None:
    """Synthetic 192 kHz SDM signal with 2nd-order noise shaping and ultrasonic idle tone."""
    sr = 192000
    dur = 1.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(7)

    tone = generate_997hz(dur, sr, amplitude_dbfs=-6.0, channels=1)[:, 0]
    # 2nd-order noise shaping: apply (1 - z^-1)^2 to white noise (realistic ~-45 dBFS OOB noise)
    white = rng.normal(0.0, 0.0025, size=n + 2)
    shaped_noise = white[2:] - 2.0 * white[1:-1] + white[:-2]
    # Inject a distinct ultrasonic idle tone at 37.5 kHz (-65 dBFS, well above local ~-92 dBFS/bin floor)
    idle_tone = (10.0 ** (-65.0 / 20.0)) * np.sin(2.0 * np.pi * 37500.0 * t)
    sig = tone + shaped_noise + idle_tone

    res = measure_modulator_metrics(sig, sr, expected_freq_hz=997.0)
    m = res["metrics"]
    mod = m["modulator"]
    assert mod["noise_shaping_slope_db_per_oct"] is not None
    # (1 - z^-1)^2 rises ~10 dB/oct in 20-80 kHz and flattens approaching 96 kHz Nyquist (~7.7 dB/oct avg)
    assert mod["noise_shaping_slope_db_per_oct"] > 6.5
    assert mod["per_channel_oob"][0]["idle_tone_count"] >= 1
    assert abs(mod["per_channel_oob"][0]["worst_idle_tone_hz"] - 37500.0) < 5.0

    # Also verify standalone spur finder ignores fundamental & harmonics and finds 37.5 kHz
    spur_res = detect_spurs(sig, sr, fundamental_hz=997.0, min_level_dbfs=-120.0)
    assert spur_res["spur_count"] >= 1
    assert any(abs(s["frequency_hz"] - 37500.0) < 5.0 for s in spur_res["spurs"])


def test_imd_ccif_and_smpte() -> None:
    """Clean IMD signals measure ultra-low IMD; cubic/quadratic nonlinearity elevates IMD cleanly."""
    sr = 96000
    dur = 1.0

    clean_ccif = generate_ccif_imd(dur, sr, amplitude_dbfs=-3.0, channels=1)
    res_clean = measure_imd(clean_ccif, sr, mode="ccif")
    assert res_clean["metrics"]["imd_total_db"] < -130.0

    # Inject 2nd & 3rd order nonlinearity: y = x + 0.01*x^2 + 0.01*x^3
    dist_ccif = clean_ccif + 0.01 * (clean_ccif**2) + 0.01 * (clean_ccif**3)
    res_dist = measure_imd(dist_ccif, sr, mode="ccif")
    assert res_dist["metrics"]["imd_total_db"] > -60.0
    assert res_dist["metrics"]["per_channel"][0]["imd_d2_db"] > -65.0
    assert res_dist["metrics"]["per_channel"][0]["imd_d3_db"] > -65.0

    clean_smpte = generate_smpte_imd(dur, sr, amplitude_dbfs=-3.0, channels=1)
    res_smpte_clean = measure_imd(clean_smpte, sr, mode="smpte")
    assert res_smpte_clean["metrics"]["imd_total_db"] < -130.0

    dist_smpte = clean_smpte + 0.02 * (clean_smpte**2) + 0.02 * (clean_smpte**3)
    res_smpte_dist = measure_imd(dist_smpte, sr, mode="smpte")
    assert res_smpte_dist["metrics"]["imd_total_db"] > -50.0


def test_verify_grid_44k1_48k_and_imaging() -> None:
    """Verify exact grid pass, 44.1<->48 mismatch detection, and ultrasonic imaging detection."""
    sr = 192000
    dur = 1.0
    expected = 1000.0

    # 1. Exact grid match
    sig_ok = generate_sine(expected, dur, sr, amplitude_dbfs=-3.0, channels=1)
    r_ok = verify_sample_rate_grid(sig_ok, sr, expected_freq_hz=expected, source_grid_hz=44100.0)
    assert r_ok["metrics"]["grid_passed"] is True
    assert r_ok["metrics"]["diagnosis"] == "exact_match"
    assert abs(r_ok["metrics"]["ppm_error"]) < 10.0

    # 2. 44.1 kHz played on 48 kHz clock (+8.844%)
    sig_44_as_48 = generate_sine(expected * (48000.0 / 44100.0), dur, sr, amplitude_dbfs=-3.0, channels=1)
    r_44_48 = verify_sample_rate_grid(sig_44_as_48, sr, expected_freq_hz=expected)
    assert r_44_48["metrics"]["grid_passed"] is False
    assert r_44_48["metrics"]["diagnosis"] == "grid_44k1_played_as_48k"

    # 3. 48 kHz played on 44.1 kHz clock (-8.125%)
    sig_48_as_44 = generate_sine(expected * (44100.0 / 48000.0), dur, sr, amplitude_dbfs=-3.0, channels=1)
    r_48_44 = verify_sample_rate_grid(sig_48_as_44, sr, expected_freq_hz=expected)
    assert r_48_44["metrics"]["grid_passed"] is False
    assert r_48_44["metrics"]["diagnosis"] == "grid_48k_played_as_44k1"

    # 4. Aliasing / imaging component at 44100 - 1000 = 43100 Hz (-55 dBc)
    image = generate_sine(44100.0 - expected, dur, sr, amplitude_dbfs=-58.0, channels=1)
    sig_img = sig_ok + image
    r_img = verify_sample_rate_grid(
        sig_img,
        sr,
        expected_freq_hz=expected,
        source_grid_hz=44100.0,
        image_limit_dbc=-80.0,
    )
    assert r_img["metrics"]["grid_passed"] is False
    assert r_img["metrics"]["imaging_detected"] is True
    assert any(a.kind == "aliasing_image" for a in r_img["anomalies"])


def test_detect_glitches_click_phase_dc_mute_and_intertrack() -> None:
    """Detect clean pass, single-sample click, phase discontinuity, DC jump, mute dropout, and inter-track click."""
    sr = 48000
    dur = 2.0
    clean = generate_sine(440.0, dur, sr, amplitude_dbfs=-6.0, channels=1)

    res_clean = detect_glitches(clean, sr)
    assert res_clean["metrics"]["glitch_free"] is True
    assert res_clean["metrics"]["total_glitches"] == 0

    # 1. Single-sample click at t = 0.50 s
    sig_click = clean.copy()
    sig_click[int(0.50 * sr), 0] += 0.35
    res_click = detect_glitches(sig_click, sr)
    assert res_click["metrics"]["counts"]["click"] >= 1
    assert any(
        a.kind == "click" and a.timestamp_s is not None and abs(a.timestamp_s - 0.50) < 0.02
        for a in res_click["anomalies"]
    )

    # 2. Phase discontinuity (180-degree flip at t = 1.0 s)
    sig_phase = clean.copy()
    idx_p = int(1.0 * sr)
    sig_phase[idx_p:, 0] = -sig_phase[idx_p:, 0]
    res_phase = detect_glitches(sig_phase, sr)
    assert res_phase["metrics"]["counts"]["phase_discontinuity"] >= 1
    assert any(
        a.kind == "phase_discontinuity"
        and a.timestamp_s is not None
        and abs(a.timestamp_s - 1.0) < 0.02
        for a in res_phase["anomalies"]
    )

    # 3. DC offset jump (+0.08 after t = 1.2 s)
    sig_dc = clean.copy()
    sig_dc[int(1.2 * sr) :, 0] += 0.08
    res_dc = detect_glitches(sig_dc, sr)
    assert res_dc["metrics"]["counts"]["dc_jump"] >= 1

    # 4. Mid-stream mute dropout (40 ms zeroed at t = 0.8 s)
    sig_mute = clean.copy()
    sig_mute[int(0.8 * sr) : int(0.84 * sr), 0] = 0.0
    res_mute = detect_glitches(sig_mute, sr)
    assert res_mute["metrics"]["counts"]["mute_dropout"] >= 1

    # 5. Inter-track click near a known boundary at t = 1.0 s
    sig_it = clean.copy()
    sig_it[int(1.02 * sr), 0] += 0.30
    res_it = detect_glitches(sig_it, sr, boundary_timestamps_s=[1.0])
    assert res_it["metrics"]["counts"]["inter_track_click"] >= 1
    assert any(a.kind == "inter_track_click" for a in res_it["anomalies"])


def test_dc_jump_ignores_heavy_sub_bass_and_catches_true_dc_step() -> None:
    """P0 #1: 46.88 Hz & 33 Hz sub-bass (0.95 amp + kick envelope) => 0 dc_jump; +0.03 DC step => exactly 1."""
    sr = 48000
    dur = 3.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr

    # Kick-drum percussive amplitude envelope hitting at 2 Hz
    kick_env = 0.55 + 0.45 * np.exp(-((t % 0.5) * 14.0))
    bass_46 = 0.95 * kick_env * np.sin(2.0 * np.pi * 46.88 * t)
    bass_33 = 0.95 * kick_env * np.sin(2.0 * np.pi * 33.0 * t)

    res_46 = detect_glitches(bass_46, sr, dc_jump_threshold=0.02)
    res_33 = detect_glitches(bass_33, sr, dc_jump_threshold=0.02)
    assert res_46["metrics"]["counts"]["dc_jump"] == 0
    assert res_33["metrics"]["counts"]["dc_jump"] == 0

    # Real +0.03 DC plateau step at t = 1.5 s on top of heavy 46.88 Hz sub-bass
    bass_with_step = bass_46.copy()
    bass_with_step[int(1.5 * sr) :] += 0.03
    res_step = detect_glitches(bass_with_step, sr, dc_jump_threshold=0.02)
    assert res_step["metrics"]["counts"]["dc_jump"] == 1
    dc_anoms = [a for a in res_step["anomalies"] if a.kind == "dc_jump"]
    assert len(dc_anoms) == 1
    assert dc_anoms[0].timestamp_s is not None and abs(dc_anoms[0].timestamp_s - 1.5) < 0.08


def test_digital_clipping_allows_legal_near_0dbfs_masters() -> None:
    """P0 #2: -0.005 dBFS sine (0.9994) is NOT hard clipping; >=3 flat full-scale or >1.0001 float IS."""
    sr = 48000
    legal_sine = generate_sine(997.0, 0.5, sr, amplitude_dbfs=-0.005, channels=2)
    assert float(np.max(np.abs(legal_sine))) > 0.999
    clipped_n, events = detect_digital_clipping(legal_sine)
    assert clipped_n == 0
    assert events == 0

    # 3 consecutive full-scale samples -> hard clip
    flat_clipped = legal_sine.copy()
    flat_clipped[1000:1003, 0] = 0.99999
    c2, e2 = detect_digital_clipping(flat_clipped)
    assert c2 == 3 and e2 == 1

    # Float overshoot > 1.0001 -> hard clip
    float_over = legal_sine.copy()
    float_over[2000, 1] = 1.005
    c3, e3 = detect_digital_clipping(float_over)
    assert c3 == 1 and e3 == 1

    # detect_glitches also surfaces hard clipping & derivative peak metrics
    gl = detect_glitches(flat_clipped, sr)
    assert gl["metrics"]["counts"]["clip"] >= 1
    assert gl["metrics"]["clipped_samples"] == 3
    assert gl["metrics"]["max_abs_d1"] > 0.0
    assert gl["metrics"]["max_abs_d2"] > 0.0
    assert gl["metrics"]["hardware_microglitch_summary"]["hard_clip_events"] >= 1


def test_log_sweep_frequency_response_checkpoints_and_rolloff() -> None:
    """Log-sweep Farina deconvolution recovers exact 20/40/80 kHz filter roll-off & latency."""
    sr = 192000
    dur = 2.0
    sweep = generate_log_sweep(dur, sr, f_start_hz=20.0, f_end_hz=90000.0, amplitude_dbfs=-3.0, channels=2)

    # 1. Unity-gain ideal pass-through with 12 ms delay
    delay_n = int(round(0.012 * sr))
    delayed = np.zeros((sweep.shape[0] + delay_n, 2), dtype=np.float64)
    delayed[delay_n:] = sweep
    res_flat = measure_log_sweep_response(
        delayed,
        sample_rate=sr,
        f_start_hz=20.0,
        f_end_hz=90000.0,
        sweep_duration_s=dur,
        checkpoints_hz=[20.0, 1000.0, 20000.0, 40000.0, 80000.0],
    )
    m_flat = res_flat["metrics"]
    assert abs(m_flat["latency_ms"] - 12.0) < 0.2
    assert abs(m_flat["deviations_by_freq_hz"]["20000"]) < 0.05
    assert abs(m_flat["deviations_by_freq_hz"]["40000"]) < 0.05
    assert abs(m_flat["deviations_by_freq_hz"]["80000"]) < 0.08

    # 2. 4th-order Butterworth LPF at fc = 28 kHz:
    #    @ 20 kHz: -10*log10(1 + (20/28)^8) = -0.29 dB
    #    @ 40 kHz: -10*log10(1 + (40/28)^8) = -12.6 dB
    #    @ 80 kHz: -10*log10(1 + (80/28)^8) = -36.5 dB (digital bilinear warping slightly steeper)
    sos = butter(4, 28000.0, btype="low", fs=sr, output="sos")
    filtered = sosfilt(sos, delayed, axis=0)
    res_lpf = measure_log_sweep_response(
        filtered,
        sample_rate=sr,
        f_start_hz=20.0,
        f_end_hz=90000.0,
        sweep_duration_s=dur,
        checkpoints_hz=[20.0, 1000.0, 20000.0, 40000.0, 80000.0],
    )
    devs = res_lpf["metrics"]["deviations_by_freq_hz"]
    assert abs(devs["1000"]) < 0.05
    assert -0.7 < devs["20000"] < -0.1
    assert -16.0 < devs["40000"] < -11.0
    assert devs["80000"] < -35.0
    assert res_lpf["metrics"]["f_minus_3db_hz"] is not None
    assert abs(res_lpf["metrics"]["f_minus_3db_hz"] - 28000.0) < 1200.0
