"""Capture & session MCP tools: capture_buffer, detect_glitches, start_session, stop_session."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import numpy as np

from sdm_lab_audio_mcp.audio.capture import (
    CaptureSession,
    LabState,
    load_audio_for_glitch_audit,
    save_artifacts,
)
from sdm_lab_audio_mcp.audio.dsd import demodulate_dsd_to_pcm, is_1bit_bipolar_dsd
from sdm_lab_audio_mcp.audio.generator import (
    generate_997hz,
    generate_ccif_imd,
    generate_log_sweep,
    generate_sine,
    generate_smpte_imd,
)
from sdm_lab_audio_mcp.audio.probes import capture_single_probe_with_meta
from sdm_lab_audio_mcp.dsp.glitches import detect_digital_clipping
from sdm_lab_audio_mcp.dsp.glitches import detect_glitches as _detect_glitches
from sdm_lab_audio_mcp.dsp.plots import render_glitch_cards_png
from sdm_lab_audio_mcp.dsp.track_monitor import analyze_track_session as _analyze_track_session
from sdm_lab_audio_mcp.dsp.track_monitor import compute_true_peak_dbtp
from sdm_lab_audio_mcp.dsp.windowing import linear_to_db
from sdm_lab_audio_mcp.models import Anomaly, ArtifactBundle, ErrorDetail, LabResponse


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


def register_capture_tools(mcp: Any, state: LabState) -> None:
    """Register buffer capture, glitch detection, and live session lifecycle tools."""

    @mcp.tool()
    def capture_buffer(
        duration_s: float = 2.0,
        stimulus: str | None = None,
        freq_hz: float = 997.0,
        amplitude_dbfs: float = -1.0,
        save_npy: bool = False,
        tag: str = "capture",
    ) -> LabResponse:
        """Capture an audio buffer (optionally playing a synthetic stimulus in loopback mode) and persist WAV/JSON."""
        p = state.active_profile
        if duration_s <= 0.0 or duration_s > 300.0:
            return _error_response(
                state,
                code="INVALID_DURATION",
                message=f"duration_s must be within (0, 300], got {duration_s}",
            )

        try:
            backend = state.get_backend()
            if stimulus is not None:
                stim_key = stimulus.lower().strip()
                if stim_key == "997hz":
                    sig = generate_997hz(duration_s, p.sample_rate, amplitude_dbfs, p.channels)
                elif stim_key == "sine":
                    sig = generate_sine(freq_hz, duration_s, p.sample_rate, amplitude_dbfs, p.channels)
                elif stim_key == "ccif":
                    sig = generate_ccif_imd(duration_s, p.sample_rate, amplitude_dbfs=amplitude_dbfs, channels=p.channels)
                elif stim_key == "smpte":
                    sig = generate_smpte_imd(duration_s, p.sample_rate, amplitude_dbfs=amplitude_dbfs, channels=p.channels)
                elif stim_key == "log_sweep":
                    sig = generate_log_sweep(duration_s, p.sample_rate, amplitude_dbfs=amplitude_dbfs, channels=p.channels)
                else:
                    return _error_response(
                        state,
                        code="UNKNOWN_STIMULUS",
                        message=f"Unsupported stimulus '{stimulus}'",
                        hint="Use one of: 'sine', '997hz', 'ccif', 'smpte', 'log_sweep'.",
                    )
                samples, sr = backend.play_and_capture(sig, sample_rate=p.sample_rate)
            else:
                samples, sr = backend.capture(duration_s=duration_s)
        except Exception as exc:
            return _error_response(
                state,
                code="CAPTURE_FAILED",
                message=str(exc),
                hint="Check audio device availability with list_audio_devices / get_adc_status.",
            )

        rms = float(np.sqrt(np.mean(samples * samples)))
        peak = float(np.max(np.abs(samples)))
        dc = float(np.mean(samples))
        tp_dbtp, isp_count = compute_true_peak_dbtp(samples, oversample=4)
        clipped, clip_events = detect_digital_clipping(samples)

        anomalies: list[Anomaly] = []
        status = "ok"
        if clipped > 0:
            status = "fail"
            anomalies.append(
                Anomaly(
                    kind="clip",
                    severity="critical",
                    level_db=round(linear_to_db(peak), 2),
                    details=(
                        f"Hard digital clipping detected: {clipped} samples "
                        f"across {clip_events} run(s)"
                    ),
                )
            )
        elif tp_dbtp > 0.0:
            status = "warn"
            anomalies.append(
                Anomaly(
                    kind="inter_sample_over",
                    severity="warn",
                    level_db=round(tp_dbtp, 2),
                    details=f"Inter-sample True Peak {tp_dbtp:+.2f} dBTP ({isp_count} points > 1.0)",
                )
            )

        metrics = {
            "duration_s": round(samples.shape[0] / float(sr), 4),
            "frames": int(samples.shape[0]),
            "channels": int(samples.shape[1]),
            "rms_dbfs": round(linear_to_db(rms) + p.calibration_offset_db, 2),
            "peak_dbfs": round(linear_to_db(peak) + p.calibration_offset_db, 2),
            "true_peak_dbtp": round(tp_dbtp, 2),
            "dc_offset_linear": round(dc, 6),
            "clipped_samples": clipped,
            "inter_sample_over_count": isp_count,
            "stimulus": stimulus,
        }

        bundle = save_artifacts(
            samples,
            sample_rate=sr,
            artifact_dir=state.artifact_dir,
            prefix=f"{tag}_{p.name}",
            metadata={
                "profile": p.name,
                "backend": p.backend,
                "source_mode": p.source_mode,
                "sample_rate": sr,
                "metrics": metrics,
            },
            save_npy=save_npy,
        )
        state.last_artifact_wav = bundle.wav_path

        return LabResponse(
            status=status,
            profile=p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=anomalies,
            artifact_path=bundle.wav_path,
            artifacts=bundle,
        )

    @mcp.tool()
    def detect_glitches(
        wav_path: str | None = None,
        probe_id: str | None = None,
        capture_fresh: bool = False,
        duration_s: float = 2.0,
        click_zscore: float = 10.0,
        dc_jump_threshold: float = 0.02,
        mute_threshold_dbfs: float = -85.0,
        mute_min_ms: float = 15.0,
        boundary_timestamps_s: list[float] | None = None,
        render_glitch_cards: bool = False,
        glitch_card_window_ms: float = 5.0,
    ) -> LabResponse:
        """Detect clicks, phase discontinuities, DC plateau jumps, mute dropouts, inter-track clicks + optional ±5 ms zoom oscillogram cards."""
        p = state.active_profile
        artifact_wav = wav_path
        detected_enc = "pcm"
        dop_raw_i32: np.ndarray | None = None
        dop_pcm_sr: int | None = None
        try:
            if artifact_wav is not None:
                samples, sr, detected_enc, dop_raw_i32, dop_pcm_sr = load_audio_for_glitch_audit(artifact_wav)
            elif probe_id is not None:
                probe = state.probes.get(probe_id)
                last = state.probes.last_captures.get(probe_id)
                if not capture_fresh and last and last.get("wav_path"):
                    artifact_wav = str(last["wav_path"])
                    samples, sr, detected_enc, dop_raw_i32, dop_pcm_sr = load_audio_for_glitch_audit(artifact_wav)
                else:
                    samples, sr, detected_enc, _ = capture_single_probe_with_meta(
                        probe,
                        duration_s=duration_s,
                        artifact_dir=state.artifact_dir,
                    )
                    bundle = save_artifacts(
                        samples,
                        sample_rate=sr,
                        artifact_dir=state.artifact_dir,
                        prefix=f"glitches_{probe.probe_id}",
                    )
                    artifact_wav = bundle.wav_path
            elif state.last_artifact_wav is not None and not capture_fresh:
                artifact_wav = state.last_artifact_wav
                samples, sr, detected_enc, dop_raw_i32, dop_pcm_sr = load_audio_for_glitch_audit(artifact_wav)
            else:
                samples, sr = state.get_backend().capture(duration_s=duration_s)
                bundle = save_artifacts(
                    samples,
                    sample_rate=sr,
                    artifact_dir=state.artifact_dir,
                    prefix=f"glitches_{p.name}",
                )
                artifact_wav = bundle.wav_path
                state.last_artifact_wav = artifact_wav
        except Exception as exc:
            return _error_response(
                state,
                code="GLITCH_SOURCE_FAILED",
                message=str(exc),
                hint="Pass wav_path, probe_id, or capture a buffer first.",
            )

        res = _detect_glitches(
            samples,
            sample_rate=sr,
            click_zscore=click_zscore,
            dc_jump_threshold=dc_jump_threshold,
            mute_threshold_dbfs=mute_threshold_dbfs,
            mute_min_ms=mute_min_ms,
            boundary_timestamps_s=boundary_timestamps_s,
            detected_encoding=detected_enc,
            dop_raw_int32=dop_raw_i32,
            dop_pcm_sample_rate=dop_pcm_sr,
        )
        anomalies = res["anomalies"]
        has_critical = any(a.severity == "critical" for a in anomalies)
        status = "fail" if has_critical else ("warn" if anomalies else "ok")

        cards_png_str: str | None = None
        if render_glitch_cards and anomalies:
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            cards_png = state.artifact_dir / f"glitch_cards_{probe_id or p.name}_{stamp}.png"
            card_sig, card_sr = samples, sr
            if res["metrics"].get("demodulated_for_glitch_scan") or is_1bit_bipolar_dsd(samples, sr):
                card_sig, card_sr = demodulate_dsd_to_pcm(samples, int(round(sr)), cutoff_hz=35000.0)
            written = render_glitch_cards_png(
                card_sig,
                sample_rate=card_sr,
                anomalies=anomalies,
                output_png=cards_png,
                window_ms=glitch_card_window_ms,
                tool_name="detect_glitches",
            )
            if written is not None:
                cards_png_str = str(written)

        metrics = dict(res["metrics"])
        if cards_png_str is not None:
            metrics["glitch_cards_png"] = cards_png_str

        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=anomalies,
            artifact_path=cards_png_str or artifact_wav,
            artifacts=ArtifactBundle(wav_path=artifact_wav, png_path=cards_png_str),
        )

    @mcp.tool()
    def start_session(
        session_name: str | None = None,
        watch_music_app: bool = True,
        poll_interval_s: float = 0.5,
        max_duration_s: float = 600.0,
    ) -> LabResponse:
        """Start a non-blocking background capture session + CoreAudio/Music.app watcher."""
        p = state.active_profile
        if state.active_session is not None and state.active_session.info().active:
            return _error_response(
                state,
                code="SESSION_ALREADY_ACTIVE",
                message=f"Session '{state.active_session.session_id}' is already running.",
                hint="Call stop_session before starting a new recording session.",
            )

        session = CaptureSession(
            profile=p.model_copy(deep=True),
            artifact_dir=state.artifact_dir,
            session_id=session_name,
            watch_music_app=watch_music_app,
            poll_interval_s=poll_interval_s,
            max_duration_s=max_duration_s,
        )
        try:
            info = session.start()
        except Exception as exc:
            return _error_response(
                state,
                code="SESSION_START_FAILED",
                message=str(exc),
                hint="Verify input device and sample_rate via get_adc_status.",
            )

        state.active_session = session
        return LabResponse(
            status="ok",
            profile=p.name,
            backend=p.backend,
            sample_rate=p.sample_rate,
            source_mode=p.source_mode,
            metrics={"session": info.model_dump()},
            anomalies=[],
            artifact_path=None,
        )

    @mcp.tool()
    def stop_session(run_analysis: bool = True) -> LabResponse:
        """Stop the active background capture session, persist WAV + CoreAudio events, and optionally analyze."""
        if state.active_session is None:
            return _error_response(
                state,
                code="NO_ACTIVE_SESSION",
                message="No capture session is currently active.",
                hint="Call start_session first.",
            )

        session = state.active_session
        state.active_session = None
        try:
            info, audio, events = session.stop()
        except Exception as exc:
            return _error_response(state, code="SESSION_STOP_FAILED", message=str(exc))

        state.completed_sessions[info.session_id] = info
        if info.wav_path:
            state.last_artifact_wav = info.wav_path

        metrics: dict[str, Any] = {
            "session": info.model_dump(),
            "events": [e.model_dump() for e in events[:32]],
        }
        anomalies: list[Anomaly] = []
        status = "ok"

        if run_analysis and audio.shape[0] > 0:
            analysis = _analyze_track_session(audio, sample_rate=info.sample_rate, events=events)
            metrics["track_analysis"] = analysis["metrics"]
            anomalies = analysis["anomalies"]
            if any(a.severity == "critical" for a in anomalies):
                status = "fail"
            elif any(a.severity == "warn" for a in anomalies):
                status = "warn"

            # Save compact analysis report JSON alongside session files
            report_path = state.artifact_dir / f"{info.session_id}_report.json"
            report_path.write_text(
                json.dumps(
                    {
                        "session": info.model_dump(),
                        "metrics": metrics["track_analysis"],
                        "anomalies": [a.model_dump() for a in anomalies],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        return LabResponse(
            status=status,
            profile=info.profile,
            backend=info.backend,
            sample_rate=info.sample_rate,
            source_mode=info.source_mode,
            metrics=metrics,
            anomalies=anomalies,
            artifact_path=info.wav_path,
        )
