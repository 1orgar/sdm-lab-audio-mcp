"""Tests for universal audio-chain probes, live pipes/files/SHM, comparison, and spectrograms."""

from __future__ import annotations

import os
import platform
import socket
import struct
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import butter, firwin, resample_poly, sosfilt

from sdm_lab_audio_mcp.audio.capture import load_audio_file_with_meta
from sdm_lab_audio_mcp.audio.dsd import (
    decode_dsd_u32,
    detect_and_unpack_dop_int32,
    pack_dop_int32,
    read_dff,
    read_dsf,
    write_dsf,
)
from sdm_lab_audio_mcp.audio.generator import (
    generate_ccif_imd,
    generate_log_sweep,
    generate_multitone,
    generate_sine,
)
from sdm_lab_audio_mcp.audio.probes import ShmRingWriter
from sdm_lab_audio_mcp.dsp.probe_compare import compare_probe_captures
from sdm_lab_audio_mcp.dsp.spectrogram import (
    compute_spectrogram_data,
    render_probe_diff_spectrogram_png,
    summarize_spectrogram,
)
from sdm_lab_audio_mcp.models import LabResponse, ProbeConfig
from sdm_lab_audio_mcp.server import create_server

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _is_valid_png(path: str | Path | None) -> bool:
    if not path:
        return False
    p = Path(path)
    return p.exists() and p.stat().st_size > 1000 and p.read_bytes()[:8] == PNG_MAGIC


def _assert_png_tool_signature(path: str | Path | None, tool_name: str) -> None:
    assert _is_valid_png(path), f"Invalid PNG: {path}"
    with Image.open(path) as img:
        sw = img.info.get("Software", "")
    assert "sdm-lab-audio-mcp" in sw, f"Missing brand in PNG Software metadata: {sw!r}"
    assert tool_name in sw, f"Expected tool '{tool_name}' in PNG Software metadata, got {sw!r}"


def test_dsp_tap_file_formats_and_multi_probe_chain_spectrograms(tmp_path: Path) -> None:
    """Attach 3 chain probes (.wav, raw .f32, .npy at 48k -> 48k -> 192k), capture concurrently, render chain PNGs."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    # Stage 1 (48 kHz WAV): clean log sweep + 997 Hz tone
    sr1 = 48000
    dur = 1.0
    sig1 = 0.5 * generate_log_sweep(dur, sr1, 80.0, 15000.0, amplitude_dbfs=-6.0, channels=2)
    sig1 += 0.5 * generate_sine(997.0, dur, sr1, amplitude_dbfs=-6.0, channels=2)
    p1_wav = tmp_path / "stage1_source.wav"
    sf.write(str(p1_wav), sig1.astype(np.float32), sr1, subtype="FLOAT")

    # Stage 2 (48 kHz raw float32 PCM): simulated DSP stage with 5 ms delay, -3 dB gain, and 6 kHz low-pass
    delay_n = int(round(0.005 * sr1))
    sos = butter(4, 6000.0, btype="low", fs=sr1, output="sos")
    sig2 = np.roll(sosfilt(sos, sig1, axis=0) * (10.0 ** (-3.0 / 20.0)), delay_n, axis=0)
    sig2[:delay_n] = 0.0
    p2_raw = tmp_path / "stage2_dsp_lpf.f32"
    sig2.astype("<f4").tofile(str(p2_raw))

    # Stage 3 (192 kHz .npy): upsampled stage with SDM ultrasonic shaping + 37.5 kHz idle tone
    sr3 = 192000
    n3 = int(dur * sr3)
    t3 = np.arange(n3, dtype=np.float64) / sr3
    rng = np.random.default_rng(99)
    white = rng.normal(0.0, 0.003, size=n3 + 2)
    shaped = white[2:] - 2.0 * white[1:-1] + white[:-2]
    tone3 = generate_sine(997.0, dur, sr3, amplitude_dbfs=-6.0, channels=1)[:, 0]
    idle = (10.0 ** (-55.0 / 20.0)) * np.sin(2.0 * np.pi * 37500.0 * t3)
    sig3 = np.column_stack([tone3 + shaped + idle, tone3 + shaped + idle])
    p3_npy = tmp_path / "stage3_modulator.npy"
    np.save(str(p3_npy), sig3)

    # Attach all 3 probes in signal-chain order
    r_a1 = tools["attach_probe"](
        probe_id="source_app",
        source_type="dsp_tap_file",
        stage="source_output",
        order=10,
        endpoint=str(p1_wav),
        channels=2,
    )
    assert r_a1.status == "ok"

    r_a2 = tools["attach_probe"](
        probe_id="dsp_lpf",
        source_type="dsp_tap_file",
        stage="dsp_stage",
        order=20,
        endpoint=str(p2_raw),
        sample_rate=sr1,
        channels=2,
        dtype="float32",
    )
    assert r_a2.status == "ok"

    r_a3 = tools["attach_probe"](
        probe_id="sdm_render",
        source_type="dsp_tap_file",
        stage="render_device",
        order=30,
        endpoint=str(p3_npy),
        sample_rate=sr3,
        channels=2,
    )
    assert r_a3.status == "ok"

    # Concurrent multi-probe capture + individual & stacked chain spectrograms!
    r_cap: LabResponse = tools["capture_probes"](
        probe_ids=["source_app", "dsp_lpf", "sdm_render"],
        duration_s=1.0,
        render_spectrograms=True,
        freq_scale="log",
        n_fft=2048,
    )
    assert r_cap.backend == "multi_probe"
    assert r_cap.metrics["succeeded_count"] == 3
    assert r_cap.metrics["failed_count"] == 0
    assert _is_valid_png(r_cap.metrics["chain_spectrogram_png"])
    for pr_summary in r_cap.metrics["probes"]:
        assert _is_valid_png(pr_summary["spectrogram_png_path"])
        assert Path(pr_summary["wav_path"]).exists()

    # The 37.5 kHz ultrasonic idle tone on stage 3 should be surfaced in anomalies!
    assert any(a.kind == "hf_needle" and a.probe_id == "sdm_render" for a in r_cap.anomalies)

    # Run measure_sine directly on attached probe 'sdm_render' via probe_id!
    r_sine = tools["measure_sine"](probe_id="sdm_render", expected_freq_hz=997.0)
    assert abs(r_sine.metrics["fundamental_hz"] - 997.0) < 0.2

    # Compare stage 1 -> stage 2: should recover ~5 ms latency, gain drop, FR deviation, and diff PNG!
    r_cmp = tools["compare_probes"](
        probe_a="source_app",
        probe_b="dsp_lpf",
        render_diff_spectrogram=True,
        n_fft=2048,
    )
    assert abs(r_cmp.metrics["latency_ms"] - 5.0) < 1.5
    assert r_cmp.metrics["gain_delta_db"] < -2.0
    assert r_cmp.metrics["fr_max_deviation_db"] is not None
    assert r_cmp.metrics["fr_max_deviation_db"] > 6.0  # 6 kHz LPF rolls off highs sharply!
    assert _is_valid_png(r_cmp.metrics["diff_spectrogram_png"])

    # Standalone render_chain_spectrograms in linear ultrasonic mode
    r_chain = tools["render_chain_spectrograms"](
        probe_ids=["source_app", "dsp_lpf", "sdm_render"],
        freq_scale="linear",
        n_fft=2048,
    )
    assert r_chain.metrics["probe_count"] == 3
    assert _is_valid_png(r_chain.metrics["chain_spectrogram_png"])


def test_dsp_tap_pipe_fifo_and_udp_streaming(tmp_path: Path) -> None:
    """Verify live raw PCM streaming through both a POSIX Named FIFO and a UDP socket probe."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}
    sr = 48000
    dur = 0.25
    sig = generate_sine(1000.0, dur, sr, amplitude_dbfs=-3.0, channels=2).astype("<f4")
    pcm_bytes = sig.tobytes()

    # 1. POSIX Named FIFO test (macOS / Linux)
    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "dsp_stage_tap.fifo"
        os.mkfifo(str(fifo_path))

        def _fifo_writer() -> None:
            # Open write-end (blocks until reader opens), write PCM in chunks, then close
            with open(fifo_path, "wb") as f:
                chunk = 8192
                for off in range(0, len(pcm_bytes), chunk):
                    f.write(pcm_bytes[off : off + chunk])
                    f.flush()
                    time.sleep(0.005)

        writer_t = threading.Thread(target=_fifo_writer, daemon=True)
        writer_t.start()

        tools["attach_probe"](
            probe_id="dsp_fifo",
            source_type="dsp_tap_pipe",
            stage="dsp_stage",
            order=15,
            endpoint=str(fifo_path),
            sample_rate=sr,
            channels=2,
            dtype="float32",
        )
        r_fifo = tools["capture_probes"](
            probe_ids=["dsp_fifo"],
            duration_s=dur,
            render_spectrograms=True,
            n_fft=1024,
        )
        writer_t.join(timeout=3.0)
        assert r_fifo.metrics["succeeded_count"] == 1
        assert abs(r_fifo.metrics["probes"][0]["peak_dbfs"] - (-3.0)) < 0.2
        assert _is_valid_png(r_fifo.metrics["probes"][0]["spectrogram_png_path"])

    # 2. UDP raw PCM stream test (pick free ephemeral port)
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe_sock.bind(("127.0.0.1", 0))
    udp_port = probe_sock.getsockname()[1]
    probe_sock.close()

    def _udp_sender() -> None:
        time.sleep(0.08)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            pkt = 4096
            for off in range(0, len(pcm_bytes), pkt):
                s.sendto(pcm_bytes[off : off + pkt], ("127.0.0.1", udp_port))
                time.sleep(0.004)
        finally:
            s.close()

    udp_t = threading.Thread(target=_udp_sender, daemon=True)
    udp_t.start()

    tools["attach_probe"](
        probe_id="dsp_udp",
        source_type="dsp_tap_pipe",
        stage="dsp_stage",
        order=25,
        endpoint=f"udp://127.0.0.1:{udp_port}",
        sample_rate=sr,
        channels=2,
        dtype="float32",
    )
    r_udp = tools["capture_probes"](
        probe_ids=["dsp_udp"],
        duration_s=dur,
        render_spectrograms=False,
    )
    udp_t.join(timeout=3.0)
    assert r_udp.metrics["succeeded_count"] == 1
    assert abs(r_udp.metrics["probes"][0]["peak_dbfs"] - (-3.0)) < 0.2


def test_capture_spectrogram_stereo_split_and_npz(tmp_path: Path) -> None:
    """Verify capture_spectrogram renders stereo split PNG, saves optional NPZ, and detects ridges."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 96000
    dur = 1.0
    ch0 = generate_sine(1000.0, dur, sr, amplitude_dbfs=-3.0, channels=1)[:, 0]
    ch1 = generate_sine(5000.0, dur, sr, amplitude_dbfs=-6.0, channels=1)[:, 0]
    stereo = np.column_stack([ch0, ch1])
    wav = tmp_path / "stereo_tones.wav"
    sf.write(str(wav), stereo.astype(np.float32), sr, subtype="FLOAT")

    res: LabResponse = tools["capture_spectrogram"](
        wav_path=str(wav),
        n_fft=4096,
        window="bh7",
        freq_scale="linear",
        channel_mode="stereo_split",
        annotate_glitches=True,
        save_npz=True,
    )
    assert res.status == "ok"
    assert _is_valid_png(res.artifacts.png_path if res.artifacts else None)
    assert res.artifacts is not None and res.artifacts.npz_path is not None
    assert Path(res.artifacts.npz_path).exists()
    assert abs(res.metrics["peak_freq_hz"] - 1000.0) < 25.0
    assert res.metrics["per_channel"] is not None
    assert len(res.metrics["per_channel"]) == 2
    assert abs(res.metrics["per_channel"][1]["peak_freq_hz"] - 5000.0) < 25.0


def test_probe_compare_polarity_inversion_and_diff_png(tmp_path: Path) -> None:
    """Verify polarity inversion and exact 10 ms lag detection + diff spectrogram rendering."""
    sr = 48000
    sig_a = generate_log_sweep(1.0, sr, 100.0, 12000.0, amplitude_dbfs=-6.0, channels=2)
    lag_n = int(round(0.010 * sr))
    sig_b = -np.roll(sig_a, lag_n, axis=0)
    sig_b[:lag_n] = 0.0

    comp = compare_probe_captures(sig_a, sr, sig_b, sr, probe_a_id="in", probe_b_id="out")
    assert comp["metrics"]["polarity_inverted"] is True
    assert abs(comp["metrics"]["latency_ms"] - 10.0) < 0.5
    assert any(a.kind == "polarity_inverted" for a in comp["anomalies"])

    sp_a = compute_spectrogram_data(sig_a, sr, n_fft=2048)[0]
    sp_b = compute_spectrogram_data(sig_b, sr, n_fft=2048)[0]
    summ, _ = summarize_spectrogram(sp_a)
    assert summ["dynamic_range_db"] > 40.0
    diff_png = render_probe_diff_spectrogram_png(sp_a, sp_b, "in", "out", tmp_path / "diff.png")
    assert _is_valid_png(diff_png)


def test_discover_probe_targets_live_macos(tmp_path: Path) -> None:
    """P0 #3: discover_probe_targets returns hog_pid, is_non_mixable, tap_capable, stream_format_summary."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    discover_fn = mcp._tool_manager._tools["discover_probe_targets"].fn
    res: LabResponse = discover_fn()
    assert isinstance(res, LabResponse)
    assert "dsp_tap_shm" in res.metrics["supported_source_types"]
    if platform.system() == "Darwin":
        assert res.metrics["coreaudio_tap_available"] is True
        out_devs = res.metrics["tappable_output_devices"]
        assert len(out_devs) >= 1
        for d in out_devs:
            for key in ("hog_pid", "is_alive", "is_running", "is_non_mixable", "stream_format_summary", "tap_capable"):
                assert key in d


def test_spectrogram_band_energy_invariance_48k_vs_768k() -> None:
    """P1 #5: integrated_dbfs matches within <= 0.02 dB between 48 kHz (NFFT=4096) and 768 kHz (NFFT=16384)."""
    sr_lo = 48000
    sr_hi = 768000
    dur = 1.0
    # Stationary signal well inside both low_mid (220+340 Hz) and mid (1000+2500 Hz) bands
    sig_48 = (
        generate_sine(240.0, dur, sr_lo, amplitude_dbfs=-10.0, channels=1)
        + generate_sine(330.0, dur, sr_lo, amplitude_dbfs=-14.0, channels=1)
        + generate_sine(1500.0, dur, sr_lo, amplitude_dbfs=-8.0, channels=1)
    )
    sig_768 = (
        generate_sine(240.0, dur, sr_hi, amplitude_dbfs=-10.0, channels=1)
        + generate_sine(330.0, dur, sr_hi, amplitude_dbfs=-14.0, channels=1)
        + generate_sine(1500.0, dur, sr_hi, amplitude_dbfs=-8.0, channels=1)
    )

    sp_48 = compute_spectrogram_data(sig_48, sr_lo, n_fft=4096, window="bh7")[0]
    sp_768 = compute_spectrogram_data(sig_768, sr_hi, n_fft=16384, window="bh7")[0]
    s48, _ = summarize_spectrogram(sp_48)
    s768, _ = summarize_spectrogram(sp_768)

    e48_mid = s48["band_stats"]["mid_500_4kHz"]["integrated_dbfs"]
    e768_mid = s768["band_stats"]["mid_500_4kHz"]["integrated_dbfs"]
    assert abs(e48_mid - e768_mid) <= 0.02

    e48_lm = s48["band_stats"]["low_mid_80_500Hz"]["integrated_dbfs"]
    e768_lm = s768["band_stats"]["low_mid_80_500Hz"]["integrated_dbfs"]
    assert abs(e48_lm - e768_lm) <= 0.02
    assert "psd_dbfs_per_rt_hz" in s768["band_stats"]["low_mid_80_500Hz"]
    assert "ultrasonic_192_384kHz" in s768["band_stats"]


def test_compare_probes_768k_341ms_delay_null_test_and_low_bands() -> None:
    """P1 #6: 48 kHz -> 768 kHz with 341 ms FIR delay gives audible_null_depth_db < -120 dB and full low/OOB bands."""
    sr_a = 48000
    sr_b = 768000
    dur = 1.5
    # Multitone spanning 40 Hz .. 15 kHz so 20_60Hz and 60_150Hz are populated
    sig_a = generate_multitone(
        [40.0, 95.0, 250.0, 997.0, 3200.0, 8500.0, 14000.0],
        duration_s=dur,
        sample_rate=sr_a,
        amplitude_dbfs=-6.0,
        channels=2,
    )
    # High-precision 16x upsampling 48k -> 768k + exact 341 ms delay + ultrasonic noise above 150 kHz
    taps = firwin(2 * 24 * 16 + 1, cutoff=1.0 / 16.0, window=("kaiser", 14.0))
    up = resample_poly(sig_a, 16, 1, axis=0, window=taps)
    delay_samples = int(round(0.341 * sr_b))
    sig_b = np.zeros_like(up)
    sig_b[delay_samples:] = up[:-delay_samples]
    # Add pure ultrasonic tone at 250 kHz (outside audible 20 Hz - 20 kHz null test, inside 192_384kHz OOB)
    t_b = np.arange(sig_b.shape[0], dtype=np.float64) / float(sr_b)
    sig_b += (10.0 ** (-50.0 / 20.0)) * np.sin(2.0 * np.pi * 250000.0 * t_b)[:, np.newaxis]

    comp = compare_probe_captures(
        sig_a,
        sr_a,
        sig_b,
        sr_b,
        probe_a_id="in_48k",
        probe_b_id="out_768k",
        max_lag_s=1.0,
        auto_align=True,
    )
    m = comp["metrics"]
    assert abs(m["latency_ms"] - 341.0) < 1.0
    assert m["audible_null_depth_db"] is not None
    assert m["audible_null_depth_db"] < -120.0
    assert "20_60Hz" in m["band_deltas_db"]
    assert "60_150Hz" in m["band_deltas_db"]
    assert "192_384kHz" in m["oob_bands_b_dbfs"]


def test_dop_dsf_dff_and_dsd_u32_decoders(tmp_path: Path) -> None:
    """P2 #7: Verify DoP 0x05/0xFA auto-unpacking (PCM->DSD64), .dsf, .dff, and dsd_u32."""
    # Synthesize a 1-bit sigma-delta DSD64 bitstream encoding a 1 kHz sine
    sr_pcm = 176400
    sr_dsd = sr_pcm * 16  # 2,822,400 Hz (DSD64)
    n_dsd = 16 * 1024  # 1024 PCM frames
    t = np.arange(n_dsd, dtype=np.float64) / float(sr_dsd)
    target = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    # 1st-order delta-sigma modulator -> {-1.0, +1.0}
    dsd = np.empty((n_dsd, 2), dtype=np.float64)
    err = 0.0
    for i in range(n_dsd):
        y = 1.0 if (target[i] - err) >= 0.0 else -1.0
        err += y - target[i]
        dsd[i, 0] = y
        dsd[i, 1] = y

    # 1. DoP in PCM_24 WAV -> load_audio_file_with_meta auto-detects DoP!
    dop_i32 = pack_dop_int32(dsd, left_justified=True)
    unpacked, eff_sr, is_dop = detect_and_unpack_dop_int32(dop_i32, sr_pcm)
    assert is_dop is True
    assert eff_sr == sr_dsd
    assert np.array_equal(unpacked, dsd)

    dop_wav = tmp_path / "test_dop.wav"
    sf.write(str(dop_wav), dop_i32, sr_pcm, subtype="PCM_24")
    loaded, sr_loaded, enc = load_audio_file_with_meta(dop_wav)
    assert enc == "dop"
    assert sr_loaded == sr_dsd
    assert np.array_equal(loaded, dsd)

    # 2. .dsf round-trip
    dsf_path = tmp_path / "test.dsf"
    write_dsf(dsf_path, dsd, sr_dsd, block_size=512)
    dsf_data, dsf_sr, dsf_enc = load_audio_file_with_meta(dsf_path)
    assert dsf_enc == "dsf" and dsf_sr == sr_dsd
    assert np.array_equal(dsf_data, dsd)
    dsf_direct, _ = read_dsf(dsf_path)
    assert dsf_direct.shape == dsd.shape

    # 3. .dff (DSDIFF) minimal valid file parse
    n_bytes_ch = n_dsd // 8
    ch0_b = np.packbits((dsd[:, 0] >= 0.0).astype(np.uint8), bitorder="big")
    ch1_b = np.packbits((dsd[:, 1] >= 0.0).astype(np.uint8), bitorder="big")
    interleaved = np.column_stack([ch0_b, ch1_b]).ravel().tobytes()
    fs_chunk = b"FS  " + struct.pack(">QI", 4, sr_dsd)
    chnl_chunk = b"CHNL" + struct.pack(">QH", 10, 2) + b"SLFTSRGT"
    cmpr_chunk = b"CMPR" + struct.pack(">Q", 4) + b"DSD "
    prop_body = b"SND " + fs_chunk + chnl_chunk + cmpr_chunk
    prop_chunk = b"PROP" + struct.pack(">Q", len(prop_body)) + prop_body
    dsd_chunk = b"DSD " + struct.pack(">Q", len(interleaved)) + interleaved
    frm8_body = b"DSD " + prop_chunk + dsd_chunk
    dff_path = tmp_path / "test.dff"
    dff_path.write_bytes(b"FRM8" + struct.pack(">Q", len(frm8_body)) + frm8_body)
    dff_data, dff_sr = read_dff(dff_path)
    assert dff_sr == sr_dsd
    assert np.array_equal(dff_data, dsd)
    _ = n_bytes_ch

    # 4. dsd_u32_be decode
    w_be = struct.pack(">II", 0xAAAAAAAA, 0x55555555)  # 1 word stereo -> 32 samples
    u32_dec = decode_dsd_u32(w_be, channels=2, byteorder="big")
    assert u32_dec.shape == (32, 2)
    assert u32_dec[0, 0] == 1.0 and u32_dec[1, 0] == -1.0
    assert u32_dec[0, 1] == -1.0 and u32_dec[1, 1] == 1.0


def test_dsp_tap_shm_ring_and_batch_configure(tmp_path: Path) -> None:
    """P2 #8 & #9: Lock-free POSIX SHM ring probe + atomic configure_probe_chain."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 48000
    dur = 0.25
    sig = generate_sine(997.0, dur, sr, amplitude_dbfs=-3.0, channels=2).astype("<f4")
    shm_name = f"sdm_probe_t_{uuid.uuid4().hex[:8]}"
    writer = ShmRingWriter(shm_name, sample_rate=sr, channels=2, dtype="float32", capacity_frames=32768)
    try:
        def _producer() -> None:
            time.sleep(0.05)
            raw = sig.tobytes()
            step = 4096
            for off in range(0, len(raw), step):
                writer.write_bytes(raw[off : off + step])
                time.sleep(0.005)

        t_prod = threading.Thread(target=_producer, daemon=True)
        t_prod.start()

        r_cfg = tools["configure_probe_chain"](
            probes=[
                ProbeConfig(
                    probe_id="shm_stage",
                    source_type="dsp_tap_shm",
                    stage="dsp_stage",
                    order=10,
                    endpoint=f"shm:///{shm_name}",
                    channels=2,
                )
            ],
            replace_all=True,
        )
        assert r_cfg.status == "ok"
        assert r_cfg.metrics["total_probes"] == 1

        r_cap = tools["capture_probes"](probe_ids=["shm_stage"], duration_s=dur, render_spectrograms=True, n_fft=1024)
        t_prod.join(timeout=3.0)
        assert r_cap.metrics["succeeded_count"] == 1
        assert abs(r_cap.metrics["probes"][0]["peak_dbfs"] - (-3.0)) < 0.2
        _assert_png_tool_signature(r_cap.metrics["probes"][0]["spectrogram_png_path"], "capture_probes")
    finally:
        writer.close(unlink=True)


def test_all_new_plots_and_tool_signatures(tmp_path: Path) -> None:
    """Verify THD plot, 3D spectrogram, 1D spectrum overlay, glitch cards, time slicing, auto_align, dashboards & tool signatures."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 96000
    dur = 1.2
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    # 997 Hz with H2 (-55 dBc), H3 (-62 dBc), plus a click at t = 0.6 s
    base = generate_sine(997.0, dur, sr, amplitude_dbfs=-3.0, channels=2)
    h2 = generate_sine(1994.0, dur, sr, amplitude_dbfs=-58.0, channels=2)
    h3 = generate_sine(2991.0, dur, sr, amplitude_dbfs=-65.0, channels=2)
    sig = base + h2 + h3
    wav_a = tmp_path / "sig_a.wav"
    sf.write(str(wav_a), sig.astype(np.float32), sr, subtype="FLOAT")

    # Stage B delayed by 15 ms with subtle click for glitch cards
    sig_b = np.roll(sig * 0.9, int(0.015 * sr), axis=0)
    sig_b[: int(0.015 * sr)] = 0.0
    sig_b[int(0.6 * sr), 0] += 0.35
    wav_b = tmp_path / "sig_b.wav"
    sf.write(str(wav_b), sig_b.astype(np.float32), sr, subtype="FLOAT")

    # 1. render_thd_plot
    r_thd = tools["render_thd_plot"](wav_path=str(wav_a), expected_freq_hz=997.0, start_s=0.1, end_s=1.1)
    assert r_thd.status == "ok"
    assert abs(r_thd.metrics["per_channel"][0]["harmonics_dbc"]["H2"] - (-55.0)) < 1.5
    _assert_png_tool_signature(r_thd.metrics["thd_plot_png"], "render_thd_plot")

    # 2. measure_sine with render_plot=True
    r_sine = tools["measure_sine"](wav_path=str(wav_a), expected_freq_hz=997.0, render_plot=True)
    _assert_png_tool_signature(r_sine.metrics["thd_plot_png"], "measure_sine")

    # 3. render_3d_spectrogram
    r_3d = tools["render_3d_spectrogram"](
        wav_path=str(wav_a),
        start_s=0.1,
        end_s=0.9,
        n_fft=2048,
        db_range_min="auto",
    )
    assert r_3d.status == "ok"
    _assert_png_tool_signature(r_3d.metrics["spectrogram_3d_png"], "render_3d_spectrogram")

    # 4. render_spectrum_overlay
    r_ov = tools["render_spectrum_overlay"](
        probe_wavs={"stage_a": str(wav_a), "stage_b": str(wav_b)},
        unit="dbfs_rt_hz",
        n_fft=8192,
        passband_inset=True,
    )
    assert r_ov.status == "ok"
    _assert_png_tool_signature(r_ov.metrics["spectrum_overlay_png"], "render_spectrum_overlay")

    # 5. render_chain_spectrograms with time slicing + auto_align
    r_ch = tools["render_chain_spectrograms"](
        probe_wavs={"stage_a": str(wav_a), "stage_b": str(wav_b)},
        start_s=0.1,
        end_s=0.8,
        auto_align=True,
        db_range_min="auto",
        n_fft=2048,
    )
    assert r_ch.metrics["auto_aligned"] is True
    _assert_png_tool_signature(r_ch.metrics["chain_spectrogram_png"], "render_chain_spectrograms")

    # 6. detect_glitches with render_glitch_cards=True
    r_gl = tools["detect_glitches"](wav_path=str(wav_b), render_glitch_cards=True)
    assert r_gl.metrics["counts"]["click"] >= 1
    _assert_png_tool_signature(r_gl.metrics["glitch_cards_png"], "detect_glitches")

    # 7. render_analysis_dashboard (all 5 plot_types!)
    ccif_wav = tmp_path / "ccif_test.wav"
    sf.write(str(ccif_wav), generate_ccif_imd(0.6, sr, amplitude_dbfs=-3.0, channels=2).astype(np.float32), sr, subtype="FLOAT")

    for ptype, src_wav in (
        ("full_dashboard", wav_a),
        ("waveform_dynamics", wav_a),
        ("phase_lissajous", wav_a),
        ("modulator_dashboard", wav_a),
        ("imd_plot", ccif_wav),
    ):
        r_dash = tools["render_analysis_dashboard"](plot_type=ptype, wav_path=str(src_wav))
        assert r_dash.status == "ok"
        _assert_png_tool_signature(r_dash.metrics["dashboard_png"], f"render_analysis_dashboard:{ptype}")
    _ = t
