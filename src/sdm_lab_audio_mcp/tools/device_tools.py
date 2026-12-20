"""Device & profile MCP tools: list_audio_devices, set_profile, get_adc_status, calibrate_gain."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sdm_lab_audio_mcp.audio.capture import LabState, load_audio_file, save_artifacts
from sdm_lab_audio_mcp.audio.coreaudio_watch import poll_music_app_state
from sdm_lab_audio_mcp.audio.devices import list_audio_devices as _list_audio_devices
from sdm_lab_audio_mcp.audio.devices import (
    query_device_nominal_sr,
    query_macos_coreaudio_summary,
)
from sdm_lab_audio_mcp.audio.generator import generate_997hz
from sdm_lab_audio_mcp.dsp.glitches import detect_digital_clipping
from sdm_lab_audio_mcp.dsp.windowing import linear_to_db
from sdm_lab_audio_mcp.models import (
    Anomaly,
    BackendType,
    ErrorDetail,
    LabResponse,
    ProfileConfig,
    SourceMode,
)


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


def register_device_tools(mcp: Any, state: LabState) -> None:
    """Register device discovery, profile selection, ADC status, and gain calibration tools."""

    @mcp.tool()
    def list_audio_devices(include_coreaudio_summary: bool = False) -> LabResponse:
        """List available macOS CoreAudio / PortAudio devices and flag BlackHole & E1DA candidates."""
        p = state.active_profile
        try:
            devices = _list_audio_devices()
        except Exception as exc:
            return _error_response(
                state,
                code="DEVICE_ENUMERATION_FAILED",
                message=str(exc),
                hint="Verify PortAudio is installed and macOS microphone/audio access is granted.",
            )

        loopback_devs = [d.name for d in devices if d.is_loopback_candidate]
        e1da_devs = [d.name for d in devices if d.is_e1da_candidate]
        metrics: dict[str, Any] = {
            "device_count": len(devices),
            "loopback_candidates": loopback_devs,
            "e1da_candidates": e1da_devs,
            "devices": [d.model_dump() for d in devices[:48]],
            "available_profiles": list(state.profiles.keys()),
        }
        if include_coreaudio_summary:
            metrics["coreaudio_summary"] = query_macos_coreaudio_summary()[:32]

        return LabResponse(
            status="ok",
            profile=p.name,
            backend=p.backend,
            sample_rate=p.sample_rate,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=[],
            artifact_path=None,
        )

    @mcp.tool()
    def set_profile(
        profile_name: str | None = None,
        backend: BackendType | None = None,
        source_mode: SourceMode | None = None,
        input_device: str | int | None = None,
        output_device: str | int | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
        calibration_offset_db: float | None = None,
        artifact_dir: str | None = None,
    ) -> LabResponse:
        """Select a named profile from config or override backend/device/sample_rate parameters."""
        if profile_name is not None:
            if profile_name in state.profiles:
                new_prof = state.profiles[profile_name].model_copy(deep=True)
            else:
                new_prof = state.active_profile.model_copy(update={"name": profile_name}, deep=True)
        else:
            new_prof = state.active_profile.model_copy(deep=True)

        updates: dict[str, Any] = {}
        if backend is not None:
            updates["backend"] = backend
        if source_mode is not None:
            updates["source_mode"] = source_mode
        if input_device is not None:
            updates["input_device"] = input_device
        if output_device is not None:
            updates["output_device"] = output_device
        if sample_rate is not None:
            if sample_rate < 8000 or sample_rate > 1_536_000:
                return _error_response(
                    state,
                    code="INVALID_SAMPLE_RATE",
                    message=f"Unsupported sample_rate={sample_rate}",
                    hint="Use a standard CoreAudio sample rate (44100, 48000, 88200, 96000, 192000, 384000).",
                )
            updates["sample_rate"] = sample_rate
        if channels is not None:
            if channels < 1 or channels > 16:
                return _error_response(
                    state,
                    code="INVALID_CHANNELS",
                    message=f"Unsupported channels={channels}",
                )
            updates["channels"] = channels
        if calibration_offset_db is not None:
            updates["calibration_offset_db"] = calibration_offset_db

        if updates:
            new_prof = ProfileConfig.model_validate({**new_prof.model_dump(), **updates})

        if artifact_dir is not None:
            state.artifact_dir = Path(artifact_dir).expanduser().resolve()

        state.active_profile = new_prof
        state.profiles[new_prof.name] = new_prof.model_copy(deep=True)

        readiness = state.get_backend().check_ready()
        anomalies: list[Anomaly] = []
        status = "ok"
        if not readiness["ready"]:
            status = "warn"
            anomalies.append(
                Anomaly(
                    kind="device_not_ready",
                    severity="warn",
                    details=(
                        f"Profile '{new_prof.name}' selected, but audio device check failed: "
                        f"in={readiness.get('input_error')}, out={readiness.get('output_error')}"
                    ),
                )
            )

        return LabResponse(
            status=status,
            profile=new_prof.name,
            backend=new_prof.backend,
            sample_rate=new_prof.sample_rate,
            source_mode=new_prof.source_mode,
            metrics={
                "active_profile": new_prof.model_dump(),
                "artifact_dir": str(state.artifact_dir),
                "device_check": readiness,
            },
            anomalies=anomalies,
            artifact_path=None,
        )

    @mcp.tool()
    def get_adc_status(check_music_app: bool = True) -> LabResponse:
        """Inspect active capture backend readiness, nominal CoreAudio SR, calibration, and Music.app state."""
        p = state.active_profile
        readiness = state.get_backend().check_ready()
        nominal_sr = query_device_nominal_sr(p.input_device, direction="input")
        music = poll_music_app_state() if check_music_app else None

        anomalies: list[Anomaly] = []
        status = "ok"
        if not readiness["ready"]:
            status = "warn"
            anomalies.append(
                Anomaly(
                    kind="device_not_ready",
                    severity="warn",
                    details=f"Capture device not ready: {readiness.get('input_error')}",
                )
            )
        if nominal_sr is not None and abs(nominal_sr - p.sample_rate) > 1.0:
            status = "warn"
            anomalies.append(
                Anomaly(
                    kind="sr_mismatch",
                    severity="warn",
                    details=(
                        f"CoreAudio nominal SR ({nominal_sr:.0f} Hz) differs from "
                        f"profile sample_rate ({p.sample_rate} Hz)"
                    ),
                )
            )

        metrics: dict[str, Any] = {
            "device_ready": readiness["ready"],
            "device_check": readiness,
            "nominal_input_sample_rate": nominal_sr,
            "calibration_offset_db": p.calibration_offset_db,
            "input_range_vrms": p.input_range_vrms,
            "last_artifact_wav": state.last_artifact_wav,
            "active_session": state.active_session.info().model_dump()
            if state.active_session is not None
            else None,
            "music_app": music.model_dump() if music is not None else None,
        }

        return LabResponse(
            status=status,
            profile=p.name,
            backend=p.backend,
            sample_rate=p.sample_rate,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=anomalies,
            artifact_path=state.last_artifact_wav,
        )

    @mcp.tool()
    def calibrate_gain(
        duration_s: float = 1.0,
        target_dbfs: float = -1.0,
        play_reference_tone: bool = False,
        wav_path: str | None = None,
        apply_offset: bool = True,
    ) -> LabResponse:
        """Measure input headroom/clipping and optionally calibrate profile offset against target_dbfs."""
        p = state.active_profile
        try:
            if wav_path is not None:
                samples, sr = load_audio_file(wav_path)
            else:
                backend = state.get_backend()
                if play_reference_tone:
                    stim = generate_997hz(
                        duration_s=duration_s,
                        sample_rate=p.sample_rate,
                        amplitude_dbfs=target_dbfs,
                        channels=p.channels,
                    )
                    samples, sr = backend.play_and_capture(stim, sample_rate=p.sample_rate)
                else:
                    samples, sr = backend.capture(duration_s=duration_s)
        except Exception as exc:
            return _error_response(
                state,
                code="CALIBRATION_CAPTURE_FAILED",
                message=str(exc),
                hint="Ensure the input device is connected, or pass wav_path for offline calibration.",
            )

        peak_per_ch = [float(np.max(np.abs(samples[:, c]))) for c in range(samples.shape[1])]
        rms_per_ch = [
            float(np.sqrt(np.mean(samples[:, c] ** 2))) for c in range(samples.shape[1])
        ]
        max_peak = max(peak_per_ch) if peak_per_ch else 0.0
        peak_dbfs = linear_to_db(max_peak)
        rms_dbfs = linear_to_db(max(rms_per_ch) if rms_per_ch else 0.0)
        headroom_db = -peak_dbfs
        computed_offset_db = round(target_dbfs - peak_dbfs, 3) if max_peak > 1e-6 else 0.0

        anomalies: list[Anomaly] = []
        status = "ok"
        clipped_n, _ = detect_digital_clipping(samples)
        if clipped_n > 0:
            status = "fail"
            anomalies.append(
                Anomaly(
                    kind="clip",
                    severity="critical",
                    level_db=round(peak_dbfs, 2),
                    details=(
                        f"Input ADC is clipping ({clipped_n} hard-clipped samples, peak={peak_dbfs:.2f} dBFS). "
                        "Reduce DAC volume or raise Cosmos ADC Vrms range."
                    ),
                )
            )
        elif peak_dbfs < -40.0:
            status = "warn"
            anomalies.append(
                Anomaly(
                    kind="low_input_level",
                    severity="warn",
                    level_db=round(peak_dbfs, 2),
                    details=f"Input level very low ({peak_dbfs:.1f} dBFS). Check routing or playback state.",
                )
            )

        if apply_offset and status != "fail" and max_peak > 1e-6:
            p.calibration_offset_db = computed_offset_db

        bundle = save_artifacts(
            samples,
            sample_rate=sr,
            artifact_dir=state.artifact_dir,
            prefix=f"calibrate_{p.name}",
            metadata={
                "profile": p.name,
                "target_dbfs": target_dbfs,
                "measured_peak_dbfs": round(peak_dbfs, 3),
                "computed_offset_db": computed_offset_db,
            },
        )
        state.last_artifact_wav = bundle.wav_path

        return LabResponse(
            status=status,
            profile=p.name,
            backend=p.backend,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics={
                "target_dbfs": target_dbfs,
                "measured_peak_dbfs": round(peak_dbfs, 3),
                "measured_rms_dbfs": round(rms_dbfs, 3),
                "headroom_db": round(headroom_db, 3),
                "channel_peaks_dbfs": [round(linear_to_db(v), 3) for v in peak_per_ch],
                "computed_offset_db": computed_offset_db,
                "applied_calibration_offset_db": p.calibration_offset_db,
            },
            anomalies=anomalies,
            artifact_path=bundle.wav_path,
            artifacts=bundle,
        )
