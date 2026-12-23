"""Contract tests for LabResponse schema, raw-array rejection, anomaly capping, and MCP tools."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from sdm_lab_audio_mcp.audio.generator import generate_997hz, generate_ccif_imd
from sdm_lab_audio_mcp.models import Anomaly, LabResponse
from sdm_lab_audio_mcp.server import create_server


def test_lab_response_unified_contract_both_backends() -> None:
    """Loopback and E1DA responses share identical required top-level schema."""
    required_keys = {
        "status",
        "profile",
        "backend",
        "sample_rate",
        "source_mode",
        "metrics",
        "anomalies",
        "artifact_path",
    }

    r_loop = LabResponse(
        status="ok",
        profile="loopback_48k",
        backend="loopback",
        sample_rate=48000,
        source_mode="synthetic",
        metrics={"sinad_db": 118.4, "thd_db": -125.0},
        anomalies=[],
        artifact_path="/tmp/a.wav",
    )
    r_e1da = LabResponse(
        status="warn",
        profile="e1da_music_app_live",
        backend="e1da",
        sample_rate=192000,
        source_mode="music_app_live",
        metrics={"true_peak_dbtp": 0.25},
        anomalies=[Anomaly(kind="inter_sample_over", severity="warn", details="ISP > 0 dBTP")],
        artifact_path="/tmp/b.wav",
    )

    assert required_keys.issubset(r_loop.model_dump().keys())
    assert required_keys.issubset(r_e1da.model_dump().keys())
    assert json.loads(r_loop.model_dump_json())["backend"] == "loopback"
    assert json.loads(r_e1da.model_dump_json())["source_mode"] == "music_app_live"


def test_lab_response_rejects_raw_arrays_in_metrics() -> None:
    """Raw audio arrays or long numeric lists must never leak into LLM MCP responses."""
    with pytest.raises(ValidationError, match="Raw array detected"):
        LabResponse(
            status="ok",
            profile="loopback_48k",
            backend="loopback",
            sample_rate=48000,
            source_mode="synthetic",
            metrics={"waveform": [0.0] * 128},
        )

    with pytest.raises(ValidationError, match="Raw numpy ndarray detected"):
        LabResponse(
            status="ok",
            profile="e1da_cosmos_192k",
            backend="e1da",
            sample_rate=192000,
            source_mode="synthetic",
            metrics={"samples": np.zeros(16)},
        )


def test_lab_response_caps_anomalies_top_n_by_severity() -> None:
    """Anomalies list is capped to top-25 prioritizing critical anomalies over info."""
    many = [
        Anomaly(kind="spur", severity="info", level_db=-120.0 + i * 0.1, details=f"info {i}")
        for i in range(35)
    ] + [
        Anomaly(kind="click", severity="critical", timestamp_s=0.5, level_db=-5.0, details="crit 1"),
        Anomaly(kind="clip", severity="critical", timestamp_s=1.0, level_db=0.0, details="crit 2"),
    ]
    resp = LabResponse(
        status="fail",
        profile="loopback_48k",
        backend="loopback",
        sample_rate=48000,
        source_mode="synthetic",
        anomalies=many,
    )
    assert len(resp.anomalies) == 25
    assert resp.anomalies[0].severity == "critical"
    assert resp.anomalies[1].severity == "critical"


def test_mcp_server_registers_all_spec_tools_and_runs_offline_wav(tmp_path: Path) -> None:
    """All 13 spec tools register on FastMCP and run cleanly on offline WAV artifacts."""
    mcp, state = create_server(artifact_dir=tmp_path)

    expected_tools = {
        "list_audio_devices",
        "set_profile",
        "get_adc_status",
        "calibrate_gain",
        "capture_buffer",
        "detect_glitches",
        "start_session",
        "stop_session",
        "measure_sine",
        "measure_modulator",
        "measure_frequency_response",
        "verify_grid",
        "run_imd",
        "analyze_track_session",
        "discover_probe_targets",
        "attach_probe",
        "configure_probe_chain",
        "detach_probe",
        "list_probes",
        "capture_probes",
        "start_probe_session",
        "stop_probe_session",
        "compare_probes",
        "capture_spectrogram",
        "render_chain_spectrograms",
        "render_spectrum_overlay",
        "render_thd_plot",
        "render_3d_spectrogram",
        "render_analysis_dashboard",
        "query_time_frequency_matrix",
        "analyze_live_transitions",
        "generate_reference_stimulus",
        "audit_pcm_bit_activity",
        "measure_dynamics_lufs_isp",
        "measure_oversampler_filter",
        "run_batch_dsp_suite",
        "export_sdmp_header_template",
    }
    registered = set(mcp._tool_manager._tools.keys())
    assert expected_tools == registered
    assert len(registered) == 37

    # Generate offline WAV fixtures and invoke tools through registered handlers
    sr = 96000
    sine_wav = tmp_path / "sine_997.wav"
    sf.write(str(sine_wav), generate_997hz(1.0, sr, -1.0, 2).astype(np.float32), sr, subtype="FLOAT")

    imd_wav = tmp_path / "ccif.wav"
    sf.write(str(imd_wav), generate_ccif_imd(1.0, sr, amplitude_dbfs=-3.0, channels=2).astype(np.float32), sr, subtype="FLOAT")

    # 1. set_profile
    set_profile_fn = mcp._tool_manager._tools["set_profile"].fn
    resp_prof = set_profile_fn(profile_name="e1da_cosmos_192k", sample_rate=sr)
    assert isinstance(resp_prof, LabResponse)
    assert resp_prof.backend == "e1da"
    assert state.active_profile.sample_rate == sr

    # 2. calibrate_gain on offline WAV
    cal_fn = mcp._tool_manager._tools["calibrate_gain"].fn
    resp_cal = cal_fn(wav_path=str(sine_wav), target_dbfs=-1.0, apply_offset=False)
    assert resp_cal.status == "ok"
    assert abs(resp_cal.metrics["measured_peak_dbfs"] - (-1.0)) < 0.05

    # 3. measure_sine
    sine_fn = mcp._tool_manager._tools["measure_sine"].fn
    resp_sine = sine_fn(wav_path=str(sine_wav), expected_freq_hz=997.0)
    assert resp_sine.status == "ok"
    assert resp_sine.metrics["sinad_db"] > 120.0

    # 4. measure_modulator
    mod_fn = mcp._tool_manager._tools["measure_modulator"].fn
    resp_mod = mod_fn(wav_path=str(sine_wav), expected_freq_hz=997.0)
    assert "modulator" in resp_mod.metrics

    # 5. verify_grid
    grid_fn = mcp._tool_manager._tools["verify_grid"].fn
    resp_grid = grid_fn(wav_path=str(sine_wav), expected_freq_hz=997.0, source_grid_hz=44100.0)
    assert resp_grid.status == "ok"
    assert resp_grid.metrics["grid_passed"] is True

    # 6. run_imd
    imd_fn = mcp._tool_manager._tools["run_imd"].fn
    resp_imd = imd_fn(wav_path=str(imd_wav), mode="ccif")
    assert resp_imd.status == "ok"
    assert resp_imd.metrics["imd_total_db"] < -110.0

    # 7. detect_glitches
    glitch_fn = mcp._tool_manager._tools["detect_glitches"].fn
    resp_gl = glitch_fn(wav_path=str(sine_wav))
    assert resp_gl.status == "ok"
    assert resp_gl.metrics["glitch_free"] is True

    # 8. analyze_track_session
    track_fn = mcp._tool_manager._tools["analyze_track_session"].fn
    resp_tr = track_fn(wav_path=str(sine_wav))
    assert resp_tr.source_mode == "music_app_live"
    assert resp_tr.metrics["active_segment_count"] == 1
