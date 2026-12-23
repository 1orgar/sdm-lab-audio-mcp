"""Comprehensive test suite for Roadmap V2 (P0.1 - P3.1 + 4.2) capabilities."""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, firwin, lfilter, minimum_phase, resample_poly, sosfilt

from sdm_lab_audio_mcp.audio.dsd import pack_dop_int32, write_dsf
from sdm_lab_audio_mcp.audio.generator import generate_log_sweep, generate_sine
from sdm_lab_audio_mcp.dsp.freq_response import compute_rbj_biquad_coeffs
from sdm_lab_audio_mcp.server import create_server


def _synthesize_2nd_order_dsd64(
    duration_s: float = 0.25,
    freq_hz: float = 997.0,
    amplitude_dbfs: float = -6.0,
    sr_dsd: int = 2_822_400,
    channels: int = 1,
    click_at_s: float | None = None,
) -> np.ndarray:
    """Fast vectorized-ish 2nd-order CIFF 1-bit Sigma-Delta Modulator for realistic DSD64 fixtures."""
    n = int(round(duration_s * sr_dsd))
    # Ensure multiple of 16 for exact DoP framing
    n = (n // 16) * 16
    t = np.arange(n, dtype=np.float64) / float(sr_dsd)
    amp = 0.5 * (10.0 ** (amplitude_dbfs / 20.0))  # 0 dB SACD = 50% modulation depth
    x = amp * np.sin(2.0 * np.pi * freq_hz * t)
    if click_at_s is not None:
        ci = int(round(click_at_s * sr_dsd))
        width = max(16, int(round(0.00015 * sr_dsd)))  # 0.15 ms baseband pulse -> passes 35 kHz LPF cleanly
        if 0 <= ci and ci + width < n:
            x[ci : ci + width] += 0.35 * np.sin(np.pi * np.arange(width) / float(width))

    rng = np.random.default_rng(7)
    # TPDF dither suppresses 2nd-order 1-bit limit-cycle idle tones (standard in audio DSD modulators)
    dither = rng.uniform(-0.35, 0.35, size=n) + rng.uniform(-0.35, 0.35, size=n)

    y = np.empty(n, dtype=np.float64)
    u1 = 0.0
    u2 = 0.0
    fb = 0.0
    for i in range(n):
        e1 = x[i] - fb
        u1 += 0.5 * e1
        u2 += 0.5 * (u1 - fb)
        out = 1.0 if (u2 + dither[i]) >= 0.0 else -1.0
        y[i] = out
        fb = out

    return np.tile(y[:, np.newaxis], (1, channels))


def test_p01_dsd_modulator_no_false_clip_and_rail_latch(tmp_path: Path) -> None:
    """P0.1: Valid 1-bit DoP/DSD64 gets status='ok' (no false PCM clip) & detects 40-bit rail latch."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    dsd = _synthesize_2nd_order_dsd64(duration_s=0.25, channels=2)
    dop_i32 = pack_dop_int32(dsd, left_justified=True)
    dop_wav = tmp_path / "healthy_dsd64_dop.wav"
    sf.write(str(dop_wav), dop_i32, 176400, subtype="PCM_24")

    resp = tools["measure_modulator"](wav_path=str(dop_wav), expected_freq_hz=997.0)
    assert resp.status == "ok", f"Unexpected anomalies: {resp.anomalies}"
    assert not any(a.kind == "clip" for a in resp.anomalies)
    mod = resp.metrics["modulator"]
    assert mod["is_1bit_dsd"] is True
    assert mod["detected_encoding"] == "dop"
    stab = mod["dsd_stability"]
    assert stab is not None
    assert stab["max_identical_bit_run"] < 20
    assert stab["max_modulation_index_64"] < 0.90
    assert 0.15 < stab["transition_density_mean"] < 0.85
    assert -15.0 < stab["demodulated_true_peak_dbtp"] < 0.0

    # Inject a genuine 40-bit rail latch -> must fail with modulator_rail_latch
    bad_dsd = dsd.copy()
    bad_dsd[20000:20040, 0] = 1.0
    bad_dsf = tmp_path / "latched_dsd64.dsf"
    write_dsf(bad_dsf, bad_dsd, sample_rate=2_822_400)

    resp_bad = tools["measure_modulator"](wav_path=str(bad_dsf), expected_freq_hz=997.0)
    assert resp_bad.status == "fail"
    assert any(a.kind == "modulator_rail_latch" and a.severity == "critical" for a in resp_bad.anomalies)
    assert resp_bad.metrics["modulator"]["dsd_stability"]["max_identical_bit_run"] >= 40


def test_p02_7th_order_ntf_slope_zero_false_hf_needle_and_real_idle_tone(tmp_path: Path) -> None:
    """P0.2: Steep 7th-order NTF (42+ dB/oct at 40-160 kHz) triggers ZERO false hf_needle; real 145 kHz spur IS caught."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 384000
    dur = 1.2
    n = int(sr * dur)
    rng = np.random.default_rng(123)

    # Synthesize 7th-order high-pass noise-shaping transfer function (~42 dB/oct from 40 kHz to 160 kHz)
    sos_hp7 = butter(7, 130000.0, btype="high", fs=sr, output="sos")
    white = rng.standard_normal(n) * 0.02
    shaped = sosfilt(sos_hp7, white)
    tone = generate_sine(997.0, dur, sr, amplitude_dbfs=-6.0, channels=1)[:, 0]
    clean_ntf = np.column_stack([tone + shaped, tone + shaped])

    clean_wav = tmp_path / "ntf7_clean.wav"
    sf.write(str(clean_wav), clean_ntf.astype(np.float32), sr, subtype="FLOAT")

    resp_clean = tools["measure_modulator"](wav_path=str(clean_wav), expected_freq_hz=997.0)
    hf_anoms = [a for a in resp_clean.anomalies if a.kind in ("hf_needle", "idle_tone")]
    assert len(hf_anoms) == 0, f"False HF spur on 7th-order NTF slope: {hf_anoms}"
    assert resp_clean.metrics["modulator"]["noise_shaping_slope_db_per_oct"] > 25.0

    # Now inject a genuine narrowband 145 kHz idle tone (-50 dBFS, ~20 dB above NTF floor)
    t = np.arange(n, dtype=np.float64) / float(sr)
    spur = (10.0 ** (-50.0 / 20.0)) * np.sin(2.0 * np.pi * 145000.0 * t)
    with_spur = clean_ntf.copy()
    with_spur[:, 0] += spur
    spur_wav = tmp_path / "ntf7_with_145k_spur.wav"
    sf.write(str(spur_wav), with_spur.astype(np.float32), sr, subtype="FLOAT")

    resp_spur = tools["measure_modulator"](wav_path=str(spur_wav), expected_freq_hz=997.0)
    assert any(
        a.kind == "hf_needle" and a.frequency_hz is not None and abs(a.frequency_hz - 145000.0) < 200.0
        for a in resp_spur.anomalies
    )


def test_p03_dop_container_audit_and_dsd_demodulated_glitches(tmp_path: Path) -> None:
    """P0.3: detect_glitches audits DoP 0x05/0xFA markers, zero-words, silence patterns, & demodulated DSD clicks."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    dsd = _synthesize_2nd_order_dsd64(duration_s=0.25, channels=2)
    dop_i32 = pack_dop_int32(dsd, left_justified=True)
    ok_wav = tmp_path / "dop_ok.wav"
    sf.write(str(ok_wav), dop_i32, 176400, subtype="PCM_24")

    r_ok = tools["detect_glitches"](wav_path=str(ok_wav))
    assert r_ok.status == "ok", f"Unexpected glitches on healthy DoP: {r_ok.anomalies}"
    assert r_ok.metrics["glitch_free"] is True
    assert r_ok.metrics["demodulated_for_glitch_scan"] is True
    assert r_ok.metrics["demodulated_sample_rate"] == 176400
    assert r_ok.metrics["dop_container_audit"]["marker_discontinuities"] == []

    # Corrupt DoP container: 1) marker break at frame 5000, 2) zero-word at frame 10000, 3) 0x6969 silence burst at 15000
    bad_u32 = dop_i32.copy().view(np.uint32)
    bad_u32[5000, 0] = (0x55 << 24) | (bad_u32[5000, 0] & 0x00FFFFFF)
    bad_u32[10000, 0] = 0x00000000
    for fi in range(15000, 15016):
        marker = 0x05 if (fi % 2 == 0) else 0xFA
        bad_u32[fi, 0] = (marker << 24) | (0x6969 << 8)
    bad_wav = tmp_path / "dop_corrupted.wav"
    sf.write(str(bad_wav), bad_u32.view(np.int32), 176400, subtype="PCM_24")

    r_bad = tools["detect_glitches"](wav_path=str(bad_wav))
    assert r_bad.status == "fail"
    audit = r_bad.metrics["dop_container_audit"]
    assert any(d["frame_index"] == 5000 for d in audit["marker_discontinuities"])
    assert any(d["frame_index"] == 10000 for d in audit["zero_word_corruptions"])
    assert any(d["frame_index"] == 15000 and d["pattern"] == "0x6969" for d in audit["silence_pattern_runs"])
    kinds = {a.kind for a in r_bad.anomalies}
    assert {"dop_marker_discontinuity", "dop_zero_word_corruption", "dop_silence_pattern_dropout"}.issubset(kinds)

    # Demodulated baseband click detection on a .dsf file
    dsd_click = _synthesize_2nd_order_dsd64(duration_s=0.25, channels=1, click_at_s=0.12)
    click_dsf = tmp_path / "dsd_click.dsf"
    write_dsf(click_dsf, dsd_click, sample_rate=2_822_400)

    r_click = tools["detect_glitches"](wav_path=str(click_dsf))
    assert r_click.metrics["demodulated_for_glitch_scan"] is True
    assert any(
        a.kind in ("click", "phase_discontinuity") and a.timestamp_s is not None and abs(a.timestamp_s - 0.12) < 0.015
        for a in r_click.anomalies
    ), f"Expected demodulated glitch near 0.12s, got: {r_click.anomalies}"


def test_p04_cross_rate_fr_48k_to_768k_and_rbj_roomeq(tmp_path: Path) -> None:
    """P0.4: Cross-rate 48k Ref -> 768k DUT FR + analytical RBJ RoomEQ verification (< 0.05 dB error, status='ok')."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr_ref = 48000
    sr_dut = 768000
    dur = 1.5
    ref_sweep = generate_log_sweep(dur, sr_ref, 20.0, 20000.0, amplitude_dbfs=-6.0, channels=2)

    biquads = [
        {"type": "peaking", "freq_hz": 1000.0, "gain_db": -4.5, "q": 2.0, "sample_rate": sr_ref},
        {"type": "low_shelf", "freq_hz": 120.0, "gain_db": 3.0, "q": 0.70710678, "sample_rate": sr_ref},
    ]
    eq_sig = ref_sweep.copy()
    for bq in biquads:
        b, a, _ = compute_rbj_biquad_coeffs(bq, default_sample_rate=sr_ref)
        eq_sig = lfilter(b, a, eq_sig, axis=0)

    # Upsample 16x from 48 kHz to 768 kHz with a brickwall flat-to-20kHz FIR oversampler
    os_taps = firwin(1025, cutoff=22000.0, fs=float(sr_dut), window=("kaiser", 12.0))
    dut_768k = resample_poly(eq_sig, 16, 1, axis=0, window=os_taps)

    ref_wav = tmp_path / "sweep_48k.wav"
    dut_wav = tmp_path / "sweep_768k_roomeq.wav"
    sf.write(str(ref_wav), ref_sweep, sr_ref, subtype="DOUBLE")
    sf.write(str(dut_wav), dut_768k.astype(np.float32), sr_dut, subtype="FLOAT")

    resp = tools["measure_frequency_response"](
        wav_path=str(dut_wav),
        reference_wav_path=str(ref_wav),
        f_start_hz=20.0,
        f_end_hz=20000.0,
        expected_biquads=biquads,
        target_tolerance_db=0.10,
        render_plot=True,
    )
    assert resp.status == "ok", f"RoomEQ target check failed: {resp.anomalies}"
    assert resp.metrics["cross_rate_mode"] is True
    assert resp.metrics["sample_rate_ref"] == sr_ref
    assert resp.metrics["sample_rate_dut"] == sr_dut
    assert resp.metrics["max_target_error_db"] < 0.05
    assert resp.metrics["group_delay_ms_mean"] is not None
    assert Path(resp.metrics["freq_response_plot_png"]).exists()


def test_p11_time_frequency_matrix_catches_4ms_burst_and_ridge(tmp_path: Path) -> None:
    """P1.1: query_time_frequency_matrix catches a 4 ms ultrasonic burst at t=0.75s hidden by global averages."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 192000
    dur = 2.0
    sig = generate_sine(997.0, dur, sr, amplitude_dbfs=-6.0, channels=2)
    # Inject 4 ms burst at t=0.75 s strictly in 55-75 kHz band
    i0 = int(round(0.75 * sr))
    nb = int(round(0.004 * sr))
    tb = np.arange(nb, dtype=np.float64) / float(sr)
    burst = 0.05 * np.sin(2.0 * np.pi * 65000.0 * tb) * np.hanning(nb)
    sig[i0 : i0 + nb, :] += burst[:, np.newaxis]

    wav = tmp_path / "burst_075s.wav"
    sf.write(str(wav), sig.astype(np.float32), sr, subtype="FLOAT")

    r_tf = tools["query_time_frequency_matrix"](
        wav_path=str(wav),
        step_ms=100.0,
        expected_freq_hz=997.0,
    )
    assert r_tf.metrics["time_steps"] <= 60
    assert len(r_tf.metrics["time_band_grid_dbfs"]) == r_tf.metrics["time_steps"]
    anoms_t = r_tf.metrics["temporal_anomalies"]
    assert any(
        ta["band"] == "ultrasonic_48_96kHz"
        and abs(ta["t_start_s"] - 0.75) < 0.03
        and ta["delta_db"] > 20.0
        for ta in anoms_t
    ), f"4 ms burst not caught in temporal_anomalies: {anoms_t}"
    assert len(r_tf.metrics["ridge_tracker"]) == r_tf.metrics["time_steps"]
    assert abs(r_tf.metrics["ridge_tracker"][0]["freq_hz"] - 997.0) < 5.0

    # Also verify capture_spectrogram(include_time_grid=True) embeds compact matrix cleanly
    r_sp = tools["capture_spectrogram"](wav_path=str(wav), include_time_grid=True, time_grid_step_ms=100.0)
    assert "time_frequency_matrix" in r_sp.metrics
    assert r_sp.metrics["time_frequency_matrix"]["time_steps"] <= 60


def test_p12_analyze_live_transitions_phase_delay_jump_and_gain_step(tmp_path: Path) -> None:
    """P1.2: analyze_live_transitions pinpoints a 4-sample delay jump at t=0.5s & smooth +6 dB gain step at t=1.2s."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 48000
    dur = 2.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    f0 = 997.0

    # Base -12 dBFS sine
    amp0 = 10.0 ** (-12.0 / 20.0)
    x = amp0 * np.sin(2.0 * np.pi * f0 * t)

    # Transition 0 at t=0.5s: bypass a 4-sample delay line (advance phase by +4 samples -> gd_jump = -4.0 samples)
    i_t0 = int(round(0.5 * sr))
    x[i_t0:] = amp0 * np.sin(2.0 * np.pi * f0 * (t[i_t0:] + 4.0 / float(sr)))

    # Transition 1 at t=1.2s: smooth 30 ms C1 cosine ramp +6.0 dB gain increase (no phase jump)
    i_t1 = int(round(1.2 * sr))
    ramp_n = int(round(0.030 * sr))
    gain = np.ones(n, dtype=np.float64)
    g_hi = 10.0 ** (6.0 / 20.0)
    w_r = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_n) / float(ramp_n)))
    gain[i_t1 - ramp_n // 2 : i_t1 - ramp_n // 2 + ramp_n] = 1.0 + (g_hi - 1.0) * w_r
    gain[i_t1 - ramp_n // 2 + ramp_n :] = g_hi
    sig = np.column_stack([x * gain, x * gain])

    wav = tmp_path / "live_toggles.wav"
    sf.write(str(wav), sig.astype(np.float32), sr, subtype="FLOAT")

    resp = tools["analyze_live_transitions"](
        wav_path=str(wav),
        transition_timestamps_s=[0.5, 1.2],
        expected_freq_hz=997.0,
    )
    assert resp.status == "fail"
    trs = resp.metrics["transitions"]
    assert len(trs) == 2

    # Transition #0: -4.0 sample group delay jump caught accurately
    assert "phase_jump" in trs[0]["flags"]
    assert abs(trs[0]["group_delay_jump_samples"] - (-4.0)) < 0.35

    # Transition #1: smooth +6 dB gain step with zero phase break
    assert abs(trs[1]["gain_step_db"] - 6.0) < 0.25
    assert abs(trs[1]["phase_jump_deg"]) < 1.0
    assert trs[1]["clean"] is True

    # 3 steady-state intervals with high local SINAD
    assert len(resp.metrics["intervals"]) == 3
    assert all(iv["local_sinad_db"] > 100.0 for iv in resp.metrics["intervals"])


def test_p13_generate_reference_stimulus_all_presets(tmp_path: Path) -> None:
    """P1.3: generate_reference_stimulus produces all 6 specialized WAV presets across bit formats."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    # 1. Inter-sample peak > +3.0 dBTP with discrete samples <= 0.0 dBFS
    r_isp = tools["generate_reference_stimulus"](
        preset="inter_sample_peak", sample_rate=48000, duration_s=0.5, bit_format="float64", target_dbtp=3.5
    )
    assert r_isp.status == "ok"
    assert r_isp.metrics["sample_peak_dbfs"] <= 0.01
    assert r_isp.metrics["measured_true_peak_16x_dbtp"] > 3.0
    assert Path(r_isp.metrics["wav_path"]).exists()

    # 2. Clipped master with plateaus + sibilance windows
    r_clip = tools["generate_reference_stimulus"](
        preset="clipped_master", sample_rate=48000, duration_s=1.0, bit_format="pcm24", drive_db=14.0
    )
    assert r_clip.status == "ok"
    assert r_clip.metrics["clipped_plateaus_3plus"] > 10
    assert len(r_clip.metrics["sibilance_windows_s"]) == 2

    # 3. Dynamic program step
    r_dyn = tools["generate_reference_stimulus"](
        preset="dynamic_program_step", sample_rate=48000, duration_s=2.0, bit_format="float32"
    )
    assert r_dyn.status == "ok"
    assert len(r_dyn.metrics["step_schedule"]) == 4

    # 4. Bandlimited white noise (verify stopband > 150 dB above 22.05 kHz at 96 kHz!)
    r_bn = tools["generate_reference_stimulus"](
        preset="bandlimited_white_noise", sample_rate=96000, duration_s=0.5, bit_format="float64"
    )
    assert r_bn.status == "ok"
    bn_data, bn_sr = sf.read(r_bn.metrics["wav_path"], dtype="float64")
    spec = np.abs(np.fft.rfft(bn_data[:, 0]))
    freqs = np.fft.rfftfreq(bn_data.shape[0], 1.0 / bn_sr)
    pass_lvl = float(np.median(spec[(freqs >= 1000) & (freqs <= 18000)]))
    stop_lvl = float(np.max(spec[freqs >= 23000]))
    assert 20.0 * np.log10(max(stop_lvl, 1e-18) / max(pass_lvl, 1e-18)) < -160.0

    # 5. Dirac impulse & 6. Multitone 32
    r_imp = tools["generate_reference_stimulus"](
        preset="dirac_impulse", sample_rate=48000, duration_s=0.25, bit_format="pcm32"
    )
    assert r_imp.status == "ok"
    assert r_imp.metrics["wav_subtype"] == "PCM_32"

    r_mt = tools["generate_reference_stimulus"](
        preset="multitone_32", sample_rate=48000, duration_s=1.0, bit_format="float64"
    )
    assert r_mt.status == "ok"
    assert r_mt.metrics["tone_count"] == 32


def test_p21_audit_pcm_bit_activity_20bit_r2r_and_bit_exact(tmp_path: Path) -> None:
    """P2.1: audit_pcm_bit_activity certifies 20-bit R2R LSB zero mask & Bit-Exact Identity diff."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 48000
    sig = generate_sine(997.0, 0.25, sr, amplitude_dbfs=-1.0, channels=2)
    i32_full = np.round(sig * float(2**31 - 1)).astype(np.int32)
    # Mask off lower 12 bits -> strict 20-bit R2R left-justified in S32_LE ([31:12] active, [11:0] zero)
    i32_20bit = (i32_full.view(np.uint32) & np.uint32(0xFFFFF000)).view(np.int32)

    r2r_wav = tmp_path / "lns15_20bit_r2r.wav"
    r2r_copy = tmp_path / "lns15_20bit_r2r_copy.wav"
    sf.write(str(r2r_wav), i32_20bit, sr, subtype="PCM_32")
    sf.write(str(r2r_copy), i32_20bit, sr, subtype="PCM_32")

    r_ok = tools["audit_pcm_bit_activity"](
        wav_path=str(r2r_wav),
        reference_wav_path=str(r2r_copy),
        expected_bit_depth=20,
    )
    assert r_ok.status == "ok", f"Unexpected anomalies: {r_ok.anomalies}"
    assert r_ok.metrics["effective_bit_depth"] == 20
    assert r_ok.metrics["lsb_zero_mask_bits"] == 12
    assert r_ok.metrics["stuck_zero_bits"] == list(range(12))
    assert len(r_ok.metrics["bit_toggle_probability"]) == 32
    assert r_ok.metrics["bit_exact_comparison"]["bit_exact"] is True
    assert r_ok.metrics["bit_exact_comparison"]["matching_frames_pct"] == 100.0
    assert r_ok.metrics["bit_exact_comparison"]["max_ulp_diff"] == 0

    # Flip 1 active bit at frame 1234 -> Bit-Exact must fail pinpointing frame 1234
    i32_mod = i32_20bit.copy()
    i32_mod[1234, 0] ^= np.int32(1 << 12)
    mod_wav = tmp_path / "lns15_20bit_modified.wav"
    sf.write(str(mod_wav), i32_mod, sr, subtype="PCM_32")

    r_diff = tools["audit_pcm_bit_activity"](
        wav_path=str(mod_wav),
        reference_wav_path=str(r2r_wav),
        expected_bit_depth=20,
    )
    assert r_diff.status == "fail"
    cmp_m = r_diff.metrics["bit_exact_comparison"]
    assert cmp_m["bit_exact"] is False
    assert cmp_m["first_diff_frame"] == 1234
    assert cmp_m["max_ulp_diff"] == 4096


def test_p22_measure_dynamics_lufs_isp_and_drc_comparison(tmp_path: Path) -> None:
    """P2.2: BS.1770-4 LUFS accuracy, 16x True Peak, clipped plateaus, & input->output DRC/De-Esser comparison."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 48000
    # ITU-R BS.1770-4 reference: 0 dBFS stereo 997 Hz sine = 0.0 LUFS -> -20 dBFS stereo = -20.0 LUFS
    ref_sine = generate_sine(997.0, 2.0, sr, amplitude_dbfs=-20.0, channels=2)
    sine_wav = tmp_path / "bs1770_ref.wav"
    sf.write(str(sine_wav), ref_sine.astype(np.float32), sr, subtype="FLOAT")

    r_lufs = tools["measure_dynamics_lufs_isp"](wav_path=str(sine_wav))
    assert r_lufs.status == "ok"
    assert abs(r_lufs.metrics["integrated_lufs"] - (-20.0)) < 0.3

    # Clipped master -> counts len_6_plus plateaus; De-Esser comparison measures 5-10 kHz attenuation
    r_cm = tools["generate_reference_stimulus"](
        preset="clipped_master", sample_rate=sr, duration_s=1.5, bit_format="float32", drive_db=14.0
    )
    cm_wav = r_cm.metrics["wav_path"]
    cm_sig, _ = sf.read(cm_wav, dtype="float64", always_2d=True)

    # Simulate a De-Esser notch (-8 dB @ 7 kHz, Q=1.5) + soft headroom -2 dB
    b_de, a_de, _ = compute_rbj_biquad_coeffs(
        {"type": "peaking", "freq_hz": 7000.0, "gain_db": -8.0, "q": 1.5, "sample_rate": sr},
        default_sample_rate=sr,
    )
    de_sig = lfilter(b_de, a_de, cm_sig, axis=0) * (10.0 ** (-2.0 / 20.0))
    de_wav = tmp_path / "deessed_out.wav"
    sf.write(str(de_wav), de_sig.astype(np.float32), sr, subtype="FLOAT")

    r_dyn = tools["measure_dynamics_lufs_isp"](wav_path=str(de_wav), input_wav_path=cm_wav)
    comp = r_dyn.metrics["processor_comparison"]
    assert comp["input_clipped_plateau_runs"]["len_6_plus"] > 0
    assert comp["sibilance_5_10khz_delta_db"] < -4.0
    assert comp["sibilance_relative_delta_db"] < -2.0
    assert len(comp["gain_reduction_trace_db"]) <= 56


def test_p23_oversampler_filter_linear_vs_min_phase_and_batch_suite(tmp_path: Path) -> None:
    """P2.3: measure_oversampler_filter separates Linear vs Minimum-Phase; run_batch_dsp_suite runs in parallel."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr_in = 48000
    sr_out = 192000

    # Symmetric Linear-Phase FIR (4x oversampling filter, fc=22 kHz)
    taps_lin = firwin(255, cutoff=22000.0, fs=float(sr_out), window=("kaiser", 10.0))
    ir_lin = np.zeros((16384, 2), dtype=np.float64)
    ir_lin[2000 : 2000 + taps_lin.size, 0] = taps_lin
    ir_lin[2000 : 2000 + taps_lin.size, 1] = taps_lin
    lin_wav = tmp_path / "fir_linear_phase.wav"
    sf.write(str(lin_wav), ir_lin, sr_out, subtype="DOUBLE")

    r_lin = tools["measure_oversampler_filter"](wav_path=str(lin_wav), input_sample_rate=sr_in, mode="impulse")
    assert r_lin.metrics["phase_type"] == "Linear-Phase"
    assert abs(r_lin.metrics["pre_ringing_energy_ratio_db"]) < 1.0
    assert r_lin.metrics["group_delay_std_ms"] < 0.02
    assert r_lin.metrics["stopband_worst_image_db"] < -75.0

    # Minimum-Phase FIR derived from same magnitude prototype (zero pre-ringing!)
    taps_min = minimum_phase(taps_lin, method="homomorphic")
    ir_min = np.zeros((16384, 2), dtype=np.float64)
    ir_min[2000 : 2000 + taps_min.size, 0] = taps_min
    ir_min[2000 : 2000 + taps_min.size, 1] = taps_min
    min_wav = tmp_path / "fir_min_phase.wav"
    sf.write(str(min_wav), ir_min, sr_out, subtype="DOUBLE")

    r_min = tools["measure_oversampler_filter"](wav_path=str(min_wav), input_sample_rate=sr_in, mode="impulse")
    assert r_min.metrics["phase_type"] == "Minimum-Phase"
    assert r_min.metrics["pre_ringing_energy_ratio_db"] < -120.0
    assert r_min.metrics["pre_ringing_duration_ms"] == 0.0

    # Parallel batch DSP suite (3 clean + 1 glitchy file)
    batch_items: list[dict[str, Any]] = []
    for k in range(3):
        s = generate_sine(997.0, 0.5, 48000, amplitude_dbfs=-3.0, channels=2)
        p_w = tmp_path / f"batch_clean_{k}.wav"
        sf.write(str(p_w), s.astype(np.float32), 48000, subtype="FLOAT")
        batch_items.append({"id": f"clean_{k}", "wav_path": str(p_w), "checks": ["modulator", "glitches", "grid"]})

    s_bad = generate_sine(997.0, 0.5, 48000, amplitude_dbfs=-3.0, channels=2)
    s_bad[12000, 0] += 0.45  # sharp click glitch
    p_bad = tmp_path / "batch_glitch.wav"
    sf.write(str(p_bad), s_bad.astype(np.float32), 48000, subtype="FLOAT")
    batch_items.append({"id": "glitch_case", "wav_path": str(p_bad), "checks": ["modulator", "glitches", "grid"]})

    r_batch = tools["run_batch_dsp_suite"](
        items=batch_items,
        max_workers=2,
        return_full_metrics_only_on_fail=True,
    )
    assert r_batch.status == "fail"
    assert r_batch.metrics["passed_count"] == 3
    assert r_batch.metrics["fail_count"] == 1
    assert len(r_batch.metrics["summary_table"]) == 4
    assert "glitch_case" in r_batch.metrics["item_details"]
    assert "clean_0" not in r_batch.metrics["item_details"]


def test_p31_network_probes_http_stream_sdm_ctl_and_sdmp_template(tmp_path: Path) -> None:
    """P3.1 + 4.2: http_stream & sdm_ctl_remote probes (including ALSA rate-mismatch detection) + SDMP v1 templates."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    # Build in-memory WAV bytes for local mock HTTP streamer / sdm-ctl
    sr = 48000
    sig = generate_sine(997.0, 0.3, sr, amplitude_dbfs=-3.0, channels=2)
    wav_bio = io.BytesIO()
    sf.write(wav_bio, sig.astype(np.float32), sr, format="WAV", subtype="FLOAT")
    wav_bytes = wav_bio.getvalue()

    server_state: dict[str, Any] = {
        "alsa_rate": 48000,
        "xruns": 0,
    }

    class _MockHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/stream.wav") or self.path.startswith("/api/v1/capture"):
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)
            elif self.path.startswith("/api/v1/status"):
                payload = json.dumps(
                    {
                        "state": "RUNNING",
                        "alsa_hw_params": {
                            "rate": server_state["alsa_rate"],
                            "format": "S32_LE",
                            "access": "MMAP_INTERLEAVED",
                            "xruns": server_state["xruns"],
                            "dop_active": False,
                            "device": "hw:1,0",
                        },
                        "capture_url": "/api/v1/capture",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = httpd.server_address[1]
    t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_srv.start()

    try:
        # 1. Attach & capture http_stream probe
        r_a1 = tools["attach_probe"](
            probe_id="upnp_http",
            source_type="http_stream",
            stage="dsp_stage",
            order=10,
            endpoint=f"http://127.0.0.1:{port}/stream.wav",
        )
        assert r_a1.status == "ok"
        assert r_a1.backend == "network_probe"

        # 2. Attach & capture sdm_ctl_remote probe (matching ALSA 48000 Hz)
        r_a2 = tools["attach_probe"](
            probe_id="sdm_ctl_dac",
            source_type="sdm_ctl_remote",
            stage="render_device",
            order=20,
            endpoint=f"http://127.0.0.1:{port}",
        )
        assert r_a2.status == "ok"

        r_cap_ok = tools["capture_probes"](
            probe_ids=["upnp_http", "sdm_ctl_dac"],
            duration_s=0.3,
            render_spectrograms=False,
        )
        assert r_cap_ok.status == "ok", f"Unexpected failure: {r_cap_ok.anomalies}"
        assert r_cap_ok.metrics["remote_alsa_status"]["sdm_ctl_dac"]["alsa_hw_params"]["rate"] == 48000
        assert r_cap_ok.metrics["remote_alsa_status"]["sdm_ctl_dac"]["alsa_rate_mismatch"] is False

        # 3. Simulate WINNER bug: ALSA opened at 44100 Hz while stream is 48000 Hz + 2 xruns!
        server_state["alsa_rate"] = 44100
        server_state["xruns"] = 2
        r_cap_mismatch = tools["capture_probes"](
            probe_ids=["sdm_ctl_dac"],
            duration_s=0.3,
            render_spectrograms=False,
        )
        assert r_cap_mismatch.status == "fail"
        kinds = {a.kind for a in r_cap_mismatch.anomalies}
        assert "remote_alsa_rate_mismatch" in kinds
        assert "remote_alsa_xrun" in kinds
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 4. Export SDMP v1 SHM header templates (C, Swift, Rust)
    for lang in ("c", "swift", "rust"):
        out_file = tmp_path / f"sdmp_{lang}.txt"
        r_tpl = tools["export_sdmp_header_template"](language=lang, output_path=str(out_file))
        assert r_tpl.status == "ok"
        assert r_tpl.metrics["header_size_bytes"] == 64
        assert r_tpl.metrics["magic_hex"] == "0x53444D50"
        assert out_file.exists()
        assert "0x5344" in out_file.read_text(encoding="utf-8")


def test_p22_drc_attack_release_and_p23_bandlimited_noise_filter(tmp_path: Path) -> None:
    """Verify DRC attack/release measurement on dynamic_program_step and bandlimited_noise filter mode."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    # 1. Dynamic program step (-45 -> -10 -> -45 -> -70 dBFS) through synthetic DRC with known attack/release
    sr = 48000
    r_step = tools["generate_reference_stimulus"](
        preset="dynamic_program_step", sample_rate=sr, duration_s=4.0, bit_format="float32"
    )
    in_wav = r_step.metrics["wav_path"]
    x_in, _ = sf.read(in_wav, dtype="float64", always_2d=True)

    # Simple envelope-follower downward compressor (threshold -25 dBFS, ratio 4:1, tau_att=20ms, tau_rel=100ms)
    mono_sq = np.mean(x_in * x_in, axis=1)
    env_lin = np.empty_like(mono_sq)
    a_att = float(np.exp(-1.0 / (0.020 * sr)))
    a_rel = float(np.exp(-1.0 / (0.100 * sr)))
    cur = 1e-6
    for i in range(mono_sq.size):
        v = float(np.sqrt(mono_sq[i]))
        cur = a_att * cur + (1.0 - a_att) * v if v > cur else a_rel * cur + (1.0 - a_rel) * v
        env_lin[i] = cur
    env_db = 20.0 * np.log10(np.maximum(env_lin, 1e-12))
    gr_db = np.where(env_db > -25.0, -0.75 * (env_db - (-25.0)), 0.0)
    x_out = x_in * (10.0 ** (gr_db / 20.0))[:, np.newaxis]
    out_wav = tmp_path / "drc_out.wav"
    sf.write(str(out_wav), x_out.astype(np.float32), sr, subtype="FLOAT")

    r_drc = tools["measure_dynamics_lufs_isp"](wav_path=str(out_wav), input_wav_path=in_wav)
    comp = r_drc.metrics["processor_comparison"]
    assert comp["gain_delta_min_db"] < -6.0
    assert comp["attack_ms"] is not None and 5.0 <= comp["attack_ms"] <= 150.0
    assert comp["release_ms"] is not None and 20.0 <= comp["release_ms"] <= 600.0

    # 2. Bandlimited white noise upsampled 4x (48k -> 192k) measured via mode="bandlimited_noise"
    r_bn = tools["generate_reference_stimulus"](
        preset="bandlimited_white_noise", sample_rate=sr, duration_s=1.0, bit_format="float64"
    )
    bn_in, _ = sf.read(r_bn.metrics["wav_path"], dtype="float64", always_2d=True)
    os_taps = firwin(513, cutoff=22000.0, fs=192000.0, window=("kaiser", 12.0))
    bn_192 = resample_poly(bn_in, 4, 1, axis=0, window=os_taps)
    bn_192_wav = tmp_path / "bn_192k.wav"
    sf.write(str(bn_192_wav), bn_192, 192000, subtype="DOUBLE")

    r_flt = tools["measure_oversampler_filter"](
        wav_path=str(bn_192_wav),
        input_sample_rate=48000,
        mode="bandlimited_noise",
    )
    assert r_flt.metrics["mode_used"] == "bandlimited_noise"
    assert r_flt.metrics["stopband_worst_image_db"] < -85.0

