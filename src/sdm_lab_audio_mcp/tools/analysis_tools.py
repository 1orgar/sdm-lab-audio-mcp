"""DSP analysis MCP tools: measure_sine, measure_modulator, verify_grid, run_imd, analyze_track_session."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sdm_lab_audio_mcp.audio.capture import LabState, load_audio_file, save_artifacts
from sdm_lab_audio_mcp.audio.generator import (
    generate_997hz,
    generate_ccif_imd,
    generate_log_sweep,
    generate_sine,
    generate_smpte_imd,
)
from sdm_lab_audio_mcp.audio.probes import capture_single_probe
from sdm_lab_audio_mcp.dsp.freq_response import measure_log_sweep_response
from sdm_lab_audio_mcp.dsp.grid_check import verify_sample_rate_grid
from sdm_lab_audio_mcp.dsp.metrics import (
    measure_imd,
    measure_modulator_metrics,
    measure_sine_metrics,
)
from sdm_lab_audio_mcp.dsp.plots import (
    render_analysis_dashboard_png,
    render_freq_response_plot_png,
    render_thd_plot_png,
)
from sdm_lab_audio_mcp.dsp.track_monitor import (
    analyze_track_session as _analyze_track_session,
)
from sdm_lab_audio_mcp.models import ArtifactBundle, CoreAudioEvent, ErrorDetail, LabResponse


def _error_response(state: LabState, code: str, message: str, hint: str | None = None) -> LabResponse:
    p = state.active_profile
    return LabResponse(
        status="error",
        profile=p.name,
        backend=p.backend,
        sample_rate=p.sample_rate,
        source_mode=p.source_mode,
        metrics={},
        anomalies=[],
        artifact_path=None,
        error=ErrorDetail(code=code, message=message, recoverable=True, hint=hint),
    )


def _acquire_audio(
    state: LabState,
    wav_path: str | None,
    duration_s: float,
    stimulus: np.ndarray | None,
    prefix: str,
    probe_id: str | None = None,
    capture_fresh: bool = False,
) -> tuple[np.ndarray, int, str | None]:
    if wav_path is not None:
        samples, sr = load_audio_file(wav_path)
        return samples, sr, wav_path

    if probe_id is not None:
        probe = state.probes.get(probe_id)
        last = state.probes.last_captures.get(probe_id)
        if not capture_fresh and last and last.get("wav_path"):
            p_wav = str(last["wav_path"])
            samples, sr = load_audio_file(p_wav)
            return samples, sr, p_wav
        samples, sr = capture_single_probe(
            probe,
            duration_s=duration_s,
            artifact_dir=state.artifact_dir,
        )
        bundle = save_artifacts(
            samples,
            sample_rate=sr,
            artifact_dir=state.artifact_dir,
            prefix=f"{prefix}_{probe.probe_id}",
        )
        state.probes.last_captures[probe_id] = {
            "wav_path": bundle.wav_path,
            "sample_rate": sr,
            "stage": probe.stage,
            "order": probe.order,
        }
        state.last_artifact_wav = bundle.wav_path
        return samples, sr, bundle.wav_path

    p = state.active_profile
    backend = state.get_backend()
    if stimulus is not None:
        samples, sr = backend.play_and_capture(stimulus, sample_rate=p.sample_rate)
    else:
        samples, sr = backend.capture(duration_s=duration_s)

    bundle = save_artifacts(
        samples,
        sample_rate=sr,
        artifact_dir=state.artifact_dir,
        prefix=f"{prefix}_{p.name}",
    )
    state.last_artifact_wav = bundle.wav_path
    return samples, sr, bundle.wav_path


def _status_from_anomalies(anomalies: list[Any], passed: bool = True) -> str:
    if not passed or any(a.severity == "critical" for a in anomalies):
        return "fail"
    if any(a.severity == "warn" for a in anomalies):
        return "warn"
    return "ok"


def register_analysis_tools(mcp: Any, state: LabState) -> None:
    """Register sine, SDM modulator, sample-rate grid, IMD, and live track session analysis tools."""

    @mcp.tool()
    def measure_sine(
        expected_freq_hz: float | None = 997.0,
        duration_s: float = 2.0,
        play_stimulus: bool = False,
        amplitude_dbfs: float = -1.0,
        wav_path: str | None = None,
        probe_id: str | None = None,
        capture_fresh: bool = False,
        window: str = "bh7",
        max_harmonics: int = 10,
        render_plot: bool = False,
    ) -> LabResponse:
        """Measure THD, THD+N, SNR, SINAD, ENOB, harmonics, DC offset, spurs, OOB noise + optional THD plot PNG."""
        p = state.active_profile
        stim = None
        if play_stimulus and wav_path is None and probe_id is None:
            freq = expected_freq_hz or 997.0
            stim = generate_sine(freq, duration_s, p.sample_rate, amplitude_dbfs, p.channels)

        try:
            samples, sr, art_path = _acquire_audio(
                state,
                wav_path=wav_path,
                duration_s=duration_s,
                stimulus=stim,
                prefix="sine",
                probe_id=probe_id,
                capture_fresh=capture_fresh,
            )
            res = measure_sine_metrics(
                samples,
                sample_rate=sr,
                expected_freq_hz=expected_freq_hz,
                audio_band_hz=p.audio_band_hz,
                oob_band_hz=p.oob_band_hz,
                max_harmonics=max_harmonics,
                window=window,
                calibration_offset_db=p.calibration_offset_db,
            )
            plot_png_str: str | None = None
            if render_plot:
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
                png_path = state.artifact_dir / f"sine_thd_{probe_id or p.name}_{stamp}.png"
                render_thd_plot_png(
                    samples,
                    sample_rate=sr,
                    output_png=png_path,
                    title=f"Sine THD & Harmonics — {probe_id or p.name}",
                    expected_freq_hz=expected_freq_hz,
                    audio_band_hz=p.audio_band_hz,
                    max_harmonics=max_harmonics,
                    window=window,
                    calibration_offset_db=p.calibration_offset_db,
                    tool_name="measure_sine",
                )
                plot_png_str = str(png_path)
        except Exception as exc:
            return _error_response(state, code="MEASURE_SINE_FAILED", message=str(exc))

        metrics = dict(res["metrics"])
        if plot_png_str:
            metrics["thd_plot_png"] = plot_png_str
        status = _status_from_anomalies(res["anomalies"])
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=res["anomalies"],
            artifact_path=plot_png_str or art_path,
            artifacts=ArtifactBundle(wav_path=art_path, png_path=plot_png_str),
        )

    @mcp.tool()
    def measure_modulator(
        expected_freq_hz: float | None = 997.0,
        duration_s: float = 2.0,
        play_stimulus: bool = False,
        amplitude_dbfs: float = -6.0,
        wav_path: str | None = None,
        probe_id: str | None = None,
        capture_fresh: bool = False,
        window: str = "bh7",
        render_plot: bool = False,
    ) -> LabResponse:
        """Measure Sigma-Delta Modulator (SDM) in-band SINAD/ENOB, ultrasonic noise-shaping slope, idle tones + optional dashboard PNG."""
        p = state.active_profile
        stim = None
        if play_stimulus and wav_path is None and probe_id is None:
            stim = (
                generate_997hz(duration_s, p.sample_rate, amplitude_dbfs, p.channels)
                if (expected_freq_hz is None or abs(expected_freq_hz - 997.0) < 0.01)
                else generate_sine(expected_freq_hz, duration_s, p.sample_rate, amplitude_dbfs, p.channels)
            )

        try:
            samples, sr, art_path = _acquire_audio(
                state,
                wav_path=wav_path,
                duration_s=duration_s,
                stimulus=stim,
                prefix="modulator",
                probe_id=probe_id,
                capture_fresh=capture_fresh,
            )
            res = measure_modulator_metrics(
                samples,
                sample_rate=sr,
                expected_freq_hz=expected_freq_hz,
                audio_band_hz=p.audio_band_hz,
                window=window,
                calibration_offset_db=p.calibration_offset_db,
            )
            plot_png_str: str | None = None
            if render_plot:
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
                png_path = state.artifact_dir / f"modulator_{probe_id or p.name}_{stamp}.png"
                render_analysis_dashboard_png(
                    samples,
                    sample_rate=sr,
                    output_png=png_path,
                    plot_type="modulator_dashboard",
                    title=f"SDM Modulator — {probe_id or p.name}",
                    expected_freq_hz=expected_freq_hz,
                    calibration_offset_db=p.calibration_offset_db,
                    tool_name="measure_modulator",
                )
                plot_png_str = str(png_path)
        except Exception as exc:
            return _error_response(state, code="MEASURE_MODULATOR_FAILED", message=str(exc))

        metrics = dict(res["metrics"])
        if plot_png_str:
            metrics["modulator_plot_png"] = plot_png_str
        status = _status_from_anomalies(res["anomalies"])
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=res["anomalies"],
            artifact_path=plot_png_str or art_path,
            artifacts=ArtifactBundle(wav_path=art_path, png_path=plot_png_str),
        )

    @mcp.tool()
    def verify_grid(
        expected_freq_hz: float = 997.0,
        source_grid_hz: float | None = None,
        tolerance_ppm: float = 150.0,
        check_aliasing: bool = True,
        image_limit_dbc: float = -80.0,
        duration_s: float = 1.5,
        play_stimulus: bool = False,
        wav_path: str | None = None,
        probe_id: str | None = None,
        capture_fresh: bool = False,
    ) -> LabResponse:
        """Verify 44.1/48 kHz clock-grid accuracy (pitch shift in ppm/cents) and imaging/aliasing suppression."""
        p = state.active_profile
        stim = None
        if play_stimulus and wav_path is None and probe_id is None:
            stim = generate_sine(expected_freq_hz, duration_s, p.sample_rate, -3.0, p.channels)

        try:
            samples, sr, art_path = _acquire_audio(
                state,
                wav_path=wav_path,
                duration_s=duration_s,
                stimulus=stim,
                prefix="grid_check",
                probe_id=probe_id,
                capture_fresh=capture_fresh,
            )
            res = verify_sample_rate_grid(
                samples,
                sample_rate=sr,
                expected_freq_hz=expected_freq_hz,
                source_grid_hz=source_grid_hz,
                tolerance_ppm=tolerance_ppm,
                check_aliasing=check_aliasing,
                image_limit_dbc=image_limit_dbc,
            )
        except Exception as exc:
            return _error_response(state, code="VERIFY_GRID_FAILED", message=str(exc))

        passed = bool(res["metrics"]["grid_passed"])
        status = _status_from_anomalies(res["anomalies"], passed=passed)
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=res["metrics"],
            anomalies=res["anomalies"],
            artifact_path=art_path,
        )

    @mcp.tool()
    def run_imd(
        mode: str = "ccif",
        f1_hz: float | None = None,
        f2_hz: float | None = None,
        duration_s: float = 2.0,
        amplitude_dbfs: float = -1.0,
        play_stimulus: bool = False,
        wav_path: str | None = None,
        probe_id: str | None = None,
        capture_fresh: bool = False,
        window: str = "bh7",
        render_plot: bool = False,
    ) -> LabResponse:
        """Run CCIF (19+20 kHz) or SMPTE (60 Hz + 7 kHz) Intermodulation Distortion analysis + optional IMD plot PNG."""
        p = state.active_profile
        stim = None
        if play_stimulus and wav_path is None and probe_id is None:
            if mode.lower().strip() == "smpte":
                stim = generate_smpte_imd(
                    duration_s,
                    p.sample_rate,
                    f_low_hz=f1_hz or 60.0,
                    f_high_hz=f2_hz or 7000.0,
                    amplitude_dbfs=amplitude_dbfs,
                    channels=p.channels,
                )
            else:
                stim = generate_ccif_imd(
                    duration_s,
                    p.sample_rate,
                    f1_hz=f1_hz or 19000.0,
                    f2_hz=f2_hz or 20000.0,
                    amplitude_dbfs=amplitude_dbfs,
                    channels=p.channels,
                )

        try:
            samples, sr, art_path = _acquire_audio(
                state,
                wav_path=wav_path,
                duration_s=duration_s,
                stimulus=stim,
                prefix=f"imd_{mode.lower()}",
                probe_id=probe_id,
                capture_fresh=capture_fresh,
            )
            res = measure_imd(
                samples,
                sample_rate=sr,
                mode=mode,
                f1_hz=f1_hz,
                f2_hz=f2_hz,
                window=window,
                calibration_offset_db=p.calibration_offset_db,
            )
            plot_png_str: str | None = None
            if render_plot:
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
                png_path = state.artifact_dir / f"imd_{mode.lower()}_{probe_id or p.name}_{stamp}.png"
                render_analysis_dashboard_png(
                    samples,
                    sample_rate=sr,
                    output_png=png_path,
                    plot_type="imd_plot",
                    title=f"IMD ({mode.upper()}) — {probe_id or p.name}",
                    imd_mode=mode,
                    calibration_offset_db=p.calibration_offset_db,
                    tool_name="run_imd",
                )
                plot_png_str = str(png_path)
        except Exception as exc:
            return _error_response(state, code="RUN_IMD_FAILED", message=str(exc))

        metrics = dict(res["metrics"])
        if plot_png_str:
            metrics["imd_plot_png"] = plot_png_str
        status = _status_from_anomalies(res["anomalies"])
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=res["anomalies"],
            artifact_path=plot_png_str or art_path,
            artifacts=ArtifactBundle(wav_path=art_path, png_path=plot_png_str),
        )

    @mcp.tool()
    def analyze_track_session(
        session_id: str | None = None,
        probe_id: str | None = None,
        wav_path: str | None = None,
        events_json_path: str | None = None,
        silence_threshold_dbfs: float = -65.0,
        min_segment_s: float = 0.25,
    ) -> LabResponse:
        """Analyze a live track session (energy segmentation, crest factor, True Peak, silence, tilt, transitions)."""
        p = state.active_profile
        target_wav = wav_path
        target_events = events_json_path

        if session_id is not None and session_id in state.completed_sessions:
            s_info = state.completed_sessions[session_id]
            target_wav = target_wav or s_info.wav_path
            target_events = target_events or s_info.events_json_path
        elif probe_id is not None and target_wav is None:
            last = state.probes.last_captures.get(probe_id)
            if last and last.get("wav_path"):
                target_wav = str(last["wav_path"])
        elif target_wav is None:
            target_wav = state.last_artifact_wav

        if target_wav is None:
            return _error_response(
                state,
                code="NO_SESSION_ARTIFACT",
                message="Provide session_id or wav_path (or record a session via start_session/stop_session).",
            )

        events: list[CoreAudioEvent] = []
        if target_events is not None:
            ev_path = Path(target_events)
            if ev_path.exists():
                raw = json.loads(ev_path.read_text(encoding="utf-8"))
                raw_list = raw.get("events", raw) if isinstance(raw, dict) else raw
                events = [CoreAudioEvent.model_validate(item) for item in raw_list]

        try:
            samples, sr = load_audio_file(target_wav)
            res = _analyze_track_session(
                samples,
                sample_rate=sr,
                events=events,
                silence_threshold_dbfs=silence_threshold_dbfs,
                min_segment_s=min_segment_s,
            )
        except Exception as exc:
            return _error_response(state, code="TRACK_ANALYSIS_FAILED", message=str(exc))

        status = _status_from_anomalies(res["anomalies"])
        return LabResponse(
            status=status,
            profile=p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode="music_app_live",
            metrics=res["metrics"],
            anomalies=res["anomalies"],
            artifact_path=target_wav,
        )

    @mcp.tool()
    def measure_frequency_response(
        f_start_hz: float = 20.0,
        f_end_hz: float | None = None,
        duration_s: float = 2.0,
        ref_freq_hz: float = 1000.0,
        checkpoints_hz: list[float] | None = None,
        amplitude_dbfs: float = -3.0,
        play_stimulus: bool = False,
        wav_path: str | None = None,
        reference_wav_path: str | None = None,
        probe_id: str | None = None,
        capture_fresh: bool = False,
        passband_warn_db: float = 0.5,
        render_plot: bool = True,
    ) -> LabResponse:
        """Run a logarithmic sine sweep (or analyze a captured sweep WAV/probe) and return frequency-response deviations at checkpoints (e.g. 20/40/80 kHz) + Bode plot."""
        p = state.active_profile
        eff_end = f_end_hz if f_end_hz is not None else min(p.sample_rate * 0.47, 90000.0)
        stim = None
        if play_stimulus and wav_path is None and probe_id is None:
            stim = generate_log_sweep(
                duration_s=duration_s,
                sample_rate=p.sample_rate,
                f_start_hz=f_start_hz,
                f_end_hz=eff_end,
                amplitude_dbfs=amplitude_dbfs,
                channels=p.channels,
            )

        try:
            samples, sr, art_path = _acquire_audio(
                state,
                wav_path=wav_path,
                duration_s=duration_s,
                stimulus=stim,
                prefix="log_sweep",
                probe_id=probe_id,
                capture_fresh=capture_fresh,
            )
            ref_sig = None
            if reference_wav_path is not None:
                ref_sig, _ = load_audio_file(reference_wav_path)
            elif stim is not None and sr == p.sample_rate:
                ref_sig = stim

            res = measure_log_sweep_response(
                samples,
                sample_rate=sr,
                f_start_hz=f_start_hz,
                f_end_hz=f_end_hz,
                sweep_duration_s=duration_s if (play_stimulus or reference_wav_path is None) else None,
                reference_signal=ref_sig,
                ref_freq_hz=ref_freq_hz,
                checkpoints_hz=checkpoints_hz,
                passband_warn_db=passband_warn_db,
                sweep_amplitude_dbfs=amplitude_dbfs,
            )
            plot_png_str: str | None = None
            if render_plot:
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
                png_path = state.artifact_dir / f"freq_response_{probe_id or p.name}_{stamp}.png"
                render_freq_response_plot_png(
                    res["plot_data"],
                    output_png=png_path,
                    title=f"Log-Sweep Frequency Response — {probe_id or p.name}",
                    tool_name="measure_frequency_response",
                )
                plot_png_str = str(png_path)
        except Exception as exc:
            return _error_response(state, code="MEASURE_FR_FAILED", message=str(exc))

        metrics = dict(res["metrics"])
        if plot_png_str:
            metrics["freq_response_plot_png"] = plot_png_str
        status = _status_from_anomalies(res["anomalies"])
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=res["anomalies"],
            artifact_path=plot_png_str or art_path,
            artifacts=ArtifactBundle(wav_path=art_path, png_path=plot_png_str),
        )
