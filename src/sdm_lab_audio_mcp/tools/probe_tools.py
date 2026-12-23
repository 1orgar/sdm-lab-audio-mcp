"""Universal audio-chain probe MCP tools for attaching, capturing, and comparing any tap point."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sdm_lab_audio_mcp.audio.capture import LabState, load_audio_file, save_artifacts
from sdm_lab_audio_mcp.audio.devices import list_audio_devices as _list_portaudio_devices
from sdm_lab_audio_mcp.audio.dsd import is_1bit_bipolar_dsd
from sdm_lab_audio_mcp.audio.linux_tap import discover_linux_targets
from sdm_lab_audio_mcp.audio.macos_tap import discover_coreaudio_targets
from sdm_lab_audio_mcp.audio.probes import (
    LINUX_TAP_TYPES,
    WINDOWS_TAP_TYPES,
    MultiProbeSession,
    generate_sdmp_header_template,
    resolve_effective_source_type,
)
from sdm_lab_audio_mcp.audio.windows_tap import discover_windows_targets
from sdm_lab_audio_mcp.dsp.glitches import detect_digital_clipping
from sdm_lab_audio_mcp.dsp.probe_compare import compare_probe_captures
from sdm_lab_audio_mcp.dsp.spectrogram import (
    compute_spectrogram_data,
    render_multi_probe_spectrogram_png,
    render_probe_diff_spectrogram_png,
    render_spectrogram_png,
    resolve_db_range,
    summarize_spectrogram,
)
from sdm_lab_audio_mcp.dsp.track_monitor import (
    analyze_track_session as _analyze_track_session,
)
from sdm_lab_audio_mcp.dsp.track_monitor import compute_true_peak_dbtp
from sdm_lab_audio_mcp.dsp.windowing import linear_to_db
from sdm_lab_audio_mcp.models import (
    Anomaly,
    ArtifactBundle,
    ErrorDetail,
    LabResponse,
    ProbeCaptureSummary,
    ProbeConfig,
    ProbeSourceType,
    ProbeStage,
)


def _probe_error(state: LabState, code: str, message: str, hint: str | None = None) -> LabResponse:
    p = state.active_profile
    return LabResponse(
        status="error",
        profile=p.name,
        backend="multi_probe",
        sample_rate=p.sample_rate,
        source_mode=p.source_mode,
        metrics={},
        anomalies=[],
        artifact_path=None,
        error=ErrorDetail(code=code, message=message, recoverable=True, hint=hint),
    )


def _backend_for_source_type(source_type: ProbeSourceType) -> Any:
    eff = resolve_effective_source_type(source_type)
    if eff == "e1da_adc":
        return "e1da"
    if eff in ("coreaudio_process_tap", "coreaudio_device_tap", "coreaudio_global_tap"):
        return "coreaudio_tap"
    if eff in LINUX_TAP_TYPES:
        return "linux_tap"
    if eff in WINDOWS_TAP_TYPES:
        return "windows_tap"
    if eff in ("dsp_tap_pipe", "dsp_tap_shm", "dsp_tap_file"):
        return "dsp_tap"
    if eff in ("http_stream", "sdm_ctl_remote"):
        return "network_probe"
    return "loopback"


def register_probe_tools(mcp: Any, state: LabState) -> None:
    """Register universal multi-probe discovery, attach/detach/batch-configure, concurrent capture, and compare tools."""

    @mcp.tool()
    def discover_probe_targets(active_processes_only: bool = False) -> LabResponse:
        """Discover all tappable audio-chain sources on macOS (arm64/Intel CoreAudio + Hog/Non-Mixable), Linux (PipeWire/PulseAudio/ALSA), & Windows (WASAPI)."""
        p = state.active_profile
        sys_name = platform.system()
        arch = platform.machine()

        if sys_name == "Darwin":
            native = discover_coreaudio_targets()
            native_backend = "coreaudio"
        elif sys_name == "Linux":
            native = discover_linux_targets()
            native_backend = native.get("backend") or "alsa"
        elif sys_name == "Windows":
            native = discover_windows_targets()
            native_backend = native.get("backend") or "wasapi"
        else:
            native = {"available": False, "process_tap_supported": False, "devices": [], "processes": [], "error": f"Unsupported OS: {sys_name}"}
            native_backend = "portaudio"

        try:
            pa_devs = _list_portaudio_devices()
        except Exception:
            pa_devs = []

        ca_devices = native.get("devices", [])
        ca_procs = native.get("processes", [])
        if active_processes_only:
            ca_procs = [pr for pr in ca_procs if pr.is_running_output]

        output_devices = [d.model_dump() for d in ca_devices if d.output_channels > 0][:32]
        input_devices = [d.model_dump() for d in ca_devices if d.input_channels > 0][:32]
        procs_out = [pr.model_dump() for pr in ca_procs[:48]]

        metrics: dict[str, Any] = {
            "platform": sys_name,
            "arch": arch,
            "native_tap_backend": native_backend,
            "native_tap_available": bool(native.get("available")),
            "coreaudio_tap_available": bool(native.get("available")) if sys_name == "Darwin" else False,
            "process_tap_supported": bool(native.get("process_tap_supported")),
            "os_version": native.get("macos_version") or native.get("os_version") or platform.platform(),
            "macos_version": native.get("macos_version") if sys_name == "Darwin" else None,
            "native_error": native.get("error"),
            "coreaudio_error": native.get("error") if sys_name == "Darwin" else None,
            "tappable_output_devices": output_devices,
            "coreaudio_input_devices": input_devices,
            "alsa_local_hw_params": native.get("alsa_local_hw_params")[:32] if native.get("alsa_local_hw_params") else None,
            "portaudio_input_candidates": [
                d.model_dump() for d in pa_devs if d.max_input_channels > 0
            ][:32],
            "audio_processes": procs_out,
            "attached_probes": [pr.model_dump() for pr in state.probes.list_ordered(enabled_only=False)],
            "supported_source_types": [
                "audio_input",
                "process_tap",
                "device_tap",
                "global_tap",
                "coreaudio_input",
                "coreaudio_process_tap",
                "coreaudio_device_tap",
                "coreaudio_global_tap",
                "pipewire_tap",
                "pulseaudio_tap",
                "alsa_capture",
                "wasapi_loopback",
                "wasapi_process_tap",
                "e1da_adc",
                "dsp_tap_pipe",
                "dsp_tap_shm",
                "dsp_tap_file",
                "http_stream",
                "sdm_ctl_remote",
            ],
        }
        return LabResponse(
            status="ok" if (native.get("available") or pa_devs) else "warn",
            profile=p.name,
            backend="multi_probe",
            sample_rate=p.sample_rate,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=[],
            artifact_path=None,
        )

    @mcp.tool()
    def attach_probe(
        probe_id: str,
        source_type: ProbeSourceType,
        stage: ProbeStage = "custom",
        order: int = 100,
        device: str | int | None = None,
        stream_index: int = 0,
        process_pid: int | None = None,
        bundle_id: str | None = None,
        endpoint: str | None = None,
        sample_rate: int | None = None,
        channels: int = 2,
        dtype: str = "float32",
        calibration_offset_db: float = 0.0,
        input_range_vrms: float | None = None,
        enabled: bool = True,
        notes: str | None = None,
    ) -> LabResponse:
        """Attach or update a named probe at any point in the macOS audio/DSP chain."""
        if not probe_id or not probe_id.strip():
            return _probe_error(state, "INVALID_PROBE_ID", "probe_id must be a non-empty string.")

        if source_type in ("coreaudio_process_tap", "process_tap") and process_pid is None and not bundle_id:
            return _probe_error(
                state,
                "MISSING_PROCESS_TARGET",
                f"{source_type} requires either process_pid or bundle_id.",
                hint="Call discover_probe_targets() to list active audio process PIDs and names.",
            )
        if source_type == "wasapi_process_tap" and process_pid is None:
            return _probe_error(
                state,
                "MISSING_PROCESS_TARGET",
                "wasapi_process_tap requires process_pid (target Windows PID).",
                hint="Call discover_probe_targets() to inspect active WASAPI audio session PIDs.",
            )
        if source_type in ("coreaudio_device_tap", "device_tap") and not device:
            return _probe_error(
                state,
                "MISSING_DEVICE_TARGET",
                f"{source_type} requires 'device' (device UID/ID or name substring).",
                hint="Call discover_probe_targets() to inspect tappable_output_devices.",
            )
        if source_type in ("dsp_tap_pipe", "dsp_tap_shm", "dsp_tap_file", "http_stream", "sdm_ctl_remote") and not endpoint:
            return _probe_error(
                state,
                "MISSING_ENDPOINT",
                f"{source_type} requires 'endpoint' (file path, FIFO, tcp://host:port, unix://, udp://host:port, shm:///name, or http://...).",
            )
        if source_type == "dsp_tap_pipe" and sample_rate is None:
            return _probe_error(
                state,
                "MISSING_SAMPLE_RATE",
                "dsp_tap_pipe requires explicit sample_rate (Hz) for raw PCM/DSD framing.",
            )

        cfg = ProbeConfig(
            probe_id=probe_id.strip(),
            source_type=source_type,
            stage=stage,
            order=order,
            device=device,
            stream_index=stream_index,
            process_pid=process_pid,
            bundle_id=bundle_id,
            endpoint=endpoint,
            sample_rate=sample_rate,
            channels=channels,
            dtype=dtype,
            calibration_offset_db=calibration_offset_db,
            input_range_vrms=input_range_vrms,
            enabled=enabled,
            notes=notes,
        )
        attached = state.probes.attach(cfg)
        ordered = state.probes.list_ordered(enabled_only=False)
        return LabResponse(
            status="ok",
            profile=state.active_profile.name,
            backend=_backend_for_source_type(source_type),
            sample_rate=attached.sample_rate or state.active_profile.sample_rate,
            source_mode=state.active_profile.source_mode,
            metrics={
                "attached_probe": attached.model_dump(),
                "total_probes": len(ordered),
                "chain_order": [f"{pr.order}:{pr.probe_id}({pr.stage})" for pr in ordered],
            },
            anomalies=[],
            artifact_path=None,
        )

    @mcp.tool()
    def configure_probe_chain(
        probes: list[ProbeConfig],
        replace_all: bool = True,
    ) -> LabResponse:
        """Atomically configure an entire multi-probe chain topology in one call (replaces sequential detach+attach RPCs)."""
        try:
            validated = [ProbeConfig.model_validate(p) for p in probes]
            ordered = state.probes.configure_chain(validated, replace_all=replace_all)
        except Exception as exc:
            return _probe_error(state, "CONFIGURE_CHAIN_FAILED", str(exc))

        primary_sr = next(
            (pr.sample_rate for pr in ordered if pr.sample_rate is not None),
            state.active_profile.sample_rate,
        )
        return LabResponse(
            status="ok",
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=int(primary_sr),
            source_mode=state.active_profile.source_mode,
            metrics={
                "replace_all": replace_all,
                "total_probes": len(ordered),
                "chain_order": [f"{pr.order}:{pr.probe_id}({pr.stage})" for pr in ordered],
                "probes": [pr.model_dump() for pr in ordered[:32]],
            },
            anomalies=[],
            artifact_path=None,
        )

    @mcp.tool()
    def detach_probe(probe_id: str) -> LabResponse:
        """Detach a registered probe by probe_id."""
        removed = state.probes.detach(probe_id)
        if not removed:
            return _probe_error(
                state,
                "PROBE_NOT_FOUND",
                f"Probe '{probe_id}' is not attached.",
            )
        ordered = state.probes.list_ordered(enabled_only=False)
        return LabResponse(
            status="ok",
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=state.active_profile.sample_rate,
            source_mode=state.active_profile.source_mode,
            metrics={
                "detached_probe_id": probe_id,
                "remaining_probes": [pr.probe_id for pr in ordered],
            },
            anomalies=[],
            artifact_path=None,
        )

    @mcp.tool()
    def list_probes() -> LabResponse:
        """List all attached audio-chain probes in signal-chain order along with latest captured artifact paths."""
        ordered = state.probes.list_ordered(enabled_only=False)
        items = []
        for pr in ordered:
            last = state.probes.last_captures.get(pr.probe_id)
            items.append(
                {
                    **pr.model_dump(),
                    "last_wav_path": last.get("wav_path") if last else None,
                    "last_spectrogram_png": last.get("png_path") if last else None,
                    "last_sample_rate": last.get("sample_rate") if last else None,
                    "last_encoding": last.get("detected_encoding") if last else None,
                }
            )
        return LabResponse(
            status="ok",
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=state.active_profile.sample_rate,
            source_mode=state.active_profile.source_mode,
            metrics={
                "probe_count": len(items),
                "probes": items[:32],
                "active_multi_session": (
                    state.probes.active_multi_session.info().model_dump()
                    if state.probes.active_multi_session is not None
                    else None
                ),
            },
            anomalies=[],
            artifact_path=None,
        )

    @mcp.tool()
    def capture_probes(
        probe_ids: list[str] | None = None,
        duration_s: float = 2.0,
        render_spectrograms: bool = True,
        freq_scale: str = "log",
        n_fft: int = 4096,
        window: str = "bh7",
        db_range_min: float | str = -140.0,
        db_range_max: float = 0.0,
        tag: str = "chain",
    ) -> LabResponse:
        """Capture audio concurrently from attached probes (hardware mHostTime aligned for CoreAudio taps) & render spectrograms."""
        if duration_s <= 0.0 or duration_s > 300.0:
            return _probe_error(state, "INVALID_DURATION", f"duration_s must be in (0, 300], got {duration_s}")

        try:
            raw_results = state.probes.capture_concurrent(
                probe_ids=probe_ids,
                duration_s=duration_s,
                artifact_dir=state.artifact_dir,
            )
        except Exception as exc:
            return _probe_error(state, "MULTI_PROBE_CAPTURE_FAILED", str(exc))

        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
        summaries: list[ProbeCaptureSummary] = []
        anomalies: list[Anomaly] = []
        chain_specs: list[tuple[str, str, Any]] = []
        remote_alsa_status: dict[str, Any] = {}
        primary_sr = state.active_profile.sample_rate
        first_wav: str | None = None

        for pid, entry in raw_results.items():
            pr: ProbeConfig = entry["probe"]
            if not entry["ok"] or entry["audio"] is None or entry["audio"].shape[0] == 0:
                err_msg = entry["error"] or "Empty capture (0 frames)"
                anomalies.append(
                    Anomaly(
                        kind="probe_capture_failed",
                        severity="critical",
                        probe_id=pid,
                        details=f"Probe '{pid}' ({pr.source_type}) failed: {err_msg}",
                    )
                )
                summaries.append(
                    ProbeCaptureSummary(
                        probe_id=pid,
                        stage=pr.stage,
                        order=pr.order,
                        source_type=pr.source_type,
                        status="error",
                        sample_rate=int(entry["sample_rate"] or 0),
                        channels=pr.channels,
                        duration_s=0.0,
                        error=err_msg,
                    )
                )
                continue

            audio: np.ndarray = entry["audio"]
            sr = int(entry["sample_rate"])
            enc = str(entry.get("detected_encoding", "pcm"))
            if first_wav is None:
                primary_sr = sr

            is_1bit = enc in ("dop", "dsf", "dff", "dsd_u32", "dsd_u32_be", "dsd_u32_le") or is_1bit_bipolar_dsd(
                audio, sr
            )
            rms = float(np.sqrt(np.mean(audio * audio)))
            peak = float(np.max(np.abs(audio)))
            if is_1bit:
                tp_dbtp, isp_overs = 0.0, 0
                clipped, clip_events = 0, 0
            else:
                tp_dbtp, isp_overs = compute_true_peak_dbtp(audio, oversample=4)
                clipped, clip_events = detect_digital_clipping(audio)
            rms_db = round(linear_to_db(rms) + pr.calibration_offset_db, 2)
            peak_db = round(linear_to_db(peak) + pr.calibration_offset_db, 2)

            p_status: Any = "ok"
            if clipped > 0:
                p_status = "fail"
                anomalies.append(
                    Anomaly(
                        kind="clip",
                        severity="critical",
                        level_db=peak_db,
                        probe_id=pid,
                        details=(
                            f"Hard digital clipping on probe '{pid}': {clipped} samples "
                            f"across {clip_events} run(s)"
                        ),
                    )
                )
            elif tp_dbtp > 0.0:
                p_status = "warn"
                anomalies.append(
                    Anomaly(
                        kind="inter_sample_over",
                        severity="warn",
                        level_db=round(tp_dbtp, 2),
                        probe_id=pid,
                        details=f"Inter-sample True Peak on '{pid}': {tp_dbtp:+.2f} dBTP ({isp_overs} overs)",
                    )
                )

            cap_meta = entry.get("meta") or {}
            if cap_meta.get("alsa_hw_params"):
                remote_alsa_status[pid] = {
                    "alsa_hw_params": cap_meta["alsa_hw_params"],
                    "alsa_rate_mismatch": bool(cap_meta.get("alsa_rate_mismatch")),
                    "status_only": bool(cap_meta.get("status_only", False)),
                }
            if cap_meta.get("alsa_rate_mismatch"):
                p_status = "fail"
                alsa_hw = cap_meta.get("alsa_hw_params") or {}
                anomalies.append(
                    Anomaly(
                        kind="remote_alsa_rate_mismatch",
                        severity="critical",
                        probe_id=pid,
                        details=(
                            f"Remote sdm-ctl ALSA rate ({alsa_hw.get('rate')} Hz) does not match "
                            f"captured stream rate ({sr} Hz, encoding={enc})"
                        ),
                    )
                )
            alsa_hw = cap_meta.get("alsa_hw_params") or {}
            if isinstance(alsa_hw.get("xruns"), int) and alsa_hw["xruns"] > 0:
                if p_status == "ok":
                    p_status = "warn"
                anomalies.append(
                    Anomaly(
                        kind="remote_alsa_xrun",
                        severity="warn",
                        probe_id=pid,
                        details=f"Remote sdm-ctl reported {alsa_hw['xruns']} ALSA xrun(s)",
                    )
                )

            bundle = save_artifacts(
                audio,
                sample_rate=sr,
                artifact_dir=state.artifact_dir,
                prefix=f"{tag}_{pid}",
                metadata={
                    "probe_id": pid,
                    "stage": pr.stage,
                    "source_type": pr.source_type,
                    "detected_encoding": enc,
                    "sample_rate": sr,
                    "rms_dbfs": rms_db,
                    "peak_dbfs": peak_db,
                    "true_peak_dbtp": round(tp_dbtp, 2),
                    "capture_meta": entry.get("meta", {}),
                },
            )
            if first_wav is None:
                first_wav = bundle.wav_path
                state.last_artifact_wav = bundle.wav_path

            png_path_str: str | None = None
            if render_spectrograms:
                specs = compute_spectrogram_data(
                    audio,
                    sample_rate=sr,
                    n_fft=n_fft,
                    window=window,
                    channel_mode="mono_mix",
                    calibration_offset_db=pr.calibration_offset_db,
                )
                vmin, vmax = resolve_db_range(specs, db_range_min, db_range_max)
                png_file = state.artifact_dir / f"{tag}_{pid}_{stamp}_spec.png"
                render_spectrogram_png(
                    specs,
                    output_png=png_file,
                    title=f"Probe: {pid} ({pr.stage})",
                    freq_scale=freq_scale,
                    db_range=(vmin, vmax),
                    tool_name="capture_probes",
                )
                png_path_str = str(png_file)
                chain_specs.append((pid, pr.stage, specs[0]))
                _, sp_anoms = summarize_spectrogram(specs[0])
                for a in sp_anoms:
                    a.probe_id = pid
                    anomalies.append(a)

            state.probes.last_captures[pid] = {
                "wav_path": bundle.wav_path,
                "json_path": bundle.json_path,
                "png_path": png_path_str,
                "sample_rate": sr,
                "detected_encoding": enc,
                "stage": pr.stage,
                "order": pr.order,
            }

            summaries.append(
                ProbeCaptureSummary(
                    probe_id=pid,
                    stage=pr.stage,
                    order=pr.order,
                    source_type=pr.source_type,
                    status=p_status,
                    sample_rate=sr,
                    channels=int(audio.shape[1]),
                    duration_s=round(audio.shape[0] / float(sr), 4),
                    detected_encoding=enc,
                    rms_dbfs=rms_db,
                    peak_dbfs=peak_db,
                    true_peak_dbtp=round(tp_dbtp, 2),
                    clipped_samples=clipped,
                    wav_path=bundle.wav_path,
                    spectrogram_png_path=png_path_str,
                )
            )

        chain_png_str: str | None = None
        if render_spectrograms and len(chain_specs) >= 2:
            vmin, vmax = resolve_db_range([s for _, _, s in chain_specs], db_range_min, db_range_max)
            chain_png = state.artifact_dir / f"{tag}_multi_probe_{stamp}_chain_spec.png"
            render_multi_probe_spectrogram_png(
                chain_specs,
                output_png=chain_png,
                suptitle=f"Multi-Probe Chain Spectrograms ({len(chain_specs)} tap points)",
                freq_scale=freq_scale,
                db_range=(vmin, vmax),
                tool_name="capture_probes",
            )
            chain_png_str = str(chain_png)

        succeeded = sum(1 for s in summaries if s.status != "error")
        if succeeded == 0:
            overall = "error"
        elif any(a.severity == "critical" for a in anomalies):
            overall = "fail"
        elif any(a.severity == "warn" for a in anomalies):
            overall = "warn"
        else:
            overall = "ok"

        return LabResponse(
            status=overall,
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=primary_sr,
            source_mode=state.active_profile.source_mode,
            metrics={
                "probe_count": len(summaries),
                "succeeded_count": succeeded,
                "failed_count": len(summaries) - succeeded,
                "chain_spectrogram_png": chain_png_str,
                "remote_alsa_status": remote_alsa_status if remote_alsa_status else None,
                "probes": [s.model_dump() for s in summaries],
            },
            anomalies=anomalies,
            artifact_path=chain_png_str or first_wav,
            artifacts=ArtifactBundle(wav_path=first_wav, png_path=chain_png_str),
        )

    @mcp.tool()
    def start_probe_session(
        probe_ids: list[str] | None = None,
        session_name: str | None = None,
        watch_music_app: bool = True,
        poll_interval_s: float = 0.5,
        max_duration_s: float = 600.0,
    ) -> LabResponse:
        """Start simultaneous background recording across multiple attached probes + CoreAudio/Music.app watcher."""
        if (
            state.probes.active_multi_session is not None
            and state.probes.active_multi_session.info().active
        ):
            return _probe_error(
                state,
                "MULTI_SESSION_ALREADY_ACTIVE",
                f"Multi-probe session '{state.probes.active_multi_session.session_id}' is already running.",
                hint="Call stop_probe_session before starting a new multi-probe session.",
            )

        try:
            targets = state.probes.list_ordered(probe_ids=probe_ids, enabled_only=True)
            if not targets:
                return _probe_error(
                    state,
                    "NO_PROBES_ATTACHED",
                    "No enabled probes attached. Use attach_probe or configure_probe_chain first.",
                )
            session = MultiProbeSession(
                probes=targets,
                artifact_dir=state.artifact_dir,
                session_id=session_name,
                watch_music_app=watch_music_app,
                poll_interval_s=poll_interval_s,
                max_duration_s=max_duration_s,
            )
            info, start_errors = session.start()
        except Exception as exc:
            return _probe_error(state, "MULTI_SESSION_START_FAILED", str(exc))

        state.probes.active_multi_session = session
        anomalies = [
            Anomaly(
                kind="probe_capture_failed",
                severity="warn",
                probe_id=pid,
                details=f"Probe '{pid}' failed to start in multi-session: {err}",
            )
            for pid, err in start_errors.items()
        ]
        return LabResponse(
            status="warn" if start_errors else "ok",
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=info.sample_rate,
            source_mode="music_app_live",
            metrics={
                "session": info.model_dump(),
                "start_errors": start_errors,
            },
            anomalies=anomalies,
            artifact_path=None,
        )

    @mcp.tool()
    def stop_probe_session(
        run_analysis: bool = True,
        render_spectrograms: bool = True,
        freq_scale: str = "log",
        n_fft: int = 4096,
        db_range_min: float | str = -140.0,
        db_range_max: float = 0.0,
    ) -> LabResponse:
        """Stop the active multi-probe session, save per-probe WAVs & events, and render chain spectrograms."""
        session = state.probes.active_multi_session
        if session is None:
            return _probe_error(
                state,
                "NO_ACTIVE_MULTI_SESSION",
                "No multi-probe session is currently active.",
            )
        state.probes.active_multi_session = None
        try:
            info, results, stop_errors, events = session.stop()
        except Exception as exc:
            return _probe_error(state, "MULTI_SESSION_STOP_FAILED", str(exc))

        anomalies: list[Anomaly] = [
            Anomaly(
                kind="probe_capture_failed",
                severity="critical",
                probe_id=pid,
                details=f"Probe '{pid}' failed on stop: {err}",
            )
            for pid, err in stop_errors.items()
        ]
        probe_reports: dict[str, Any] = {}
        chain_specs: list[tuple[str, str, Any]] = []
        first_wav: str | None = None
        probe_by_id = {pr.probe_id: pr for pr in session.probes}

        for pid, (audio, sr, wav_str) in results.items():
            pr = probe_by_id[pid]
            if wav_str and first_wav is None:
                first_wav = wav_str
            entry: dict[str, Any] = {
                "stage": pr.stage,
                "sample_rate": sr,
                "frames": int(audio.shape[0]),
                "duration_s": round(audio.shape[0] / float(max(sr, 1)), 4),
                "wav_path": wav_str,
            }
            if run_analysis and audio.shape[0] > 0:
                tr = _analyze_track_session(audio, sample_rate=sr, events=events)
                entry["rms_dbfs"] = tr["metrics"]["rms_dbfs"]
                entry["true_peak_dbtp"] = tr["metrics"]["true_peak_dbtp"]
                entry["active_segment_count"] = tr["metrics"]["active_segment_count"]
                entry["glitch_counts"] = tr["metrics"]["glitch_counts"]
                for a in tr["anomalies"]:
                    a.probe_id = pid
                    anomalies.append(a)
            if render_spectrograms and audio.shape[0] > 0:
                specs = compute_spectrogram_data(audio, sample_rate=sr, n_fft=n_fft, window="bh7")
                vmin, vmax = resolve_db_range(specs, db_range_min, db_range_max)
                png_file = state.artifact_dir / f"{info.session_id}_{pid}_spec.png"
                markers = [(e.timestamp_s, e.event_type) for e in events]
                render_spectrogram_png(
                    specs,
                    output_png=png_file,
                    title=f"Session {info.session_id} | {pid} ({pr.stage})",
                    freq_scale=freq_scale,
                    db_range=(vmin, vmax),
                    event_markers=markers,
                    tool_name="stop_probe_session",
                )
                entry["spectrogram_png"] = str(png_file)
                chain_specs.append((pid, pr.stage, specs[0]))

            state.probes.last_captures[pid] = {
                "wav_path": wav_str,
                "png_path": entry.get("spectrogram_png"),
                "sample_rate": sr,
                "stage": pr.stage,
                "order": pr.order,
            }
            probe_reports[pid] = entry

        chain_png_str: str | None = None
        if render_spectrograms and len(chain_specs) >= 2:
            vmin, vmax = resolve_db_range([s for _, _, s in chain_specs], db_range_min, db_range_max)
            chain_png = state.artifact_dir / f"{info.session_id}_chain_spec.png"
            render_multi_probe_spectrogram_png(
                chain_specs,
                output_png=chain_png,
                suptitle=f"Session {info.session_id} — Multi-Probe Chain Spectrograms",
                freq_scale=freq_scale,
                db_range=(vmin, vmax),
                tool_name="stop_probe_session",
            )
            chain_png_str = str(chain_png)

        events_file = state.artifact_dir / f"{info.session_id}_events.json"
        events_file.write_text(
            json.dumps(
                {
                    "session": info.model_dump(),
                    "events": [e.model_dump() for e in events],
                    "probes": probe_reports,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        status: Any = (
            "fail"
            if any(a.severity == "critical" for a in anomalies)
            else ("warn" if any(a.severity == "warn" for a in anomalies) else "ok")
        )
        return LabResponse(
            status=status,
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=info.sample_rate,
            source_mode="music_app_live",
            metrics={
                "session": info.model_dump(),
                "events_count": len(events),
                "chain_spectrogram_png": chain_png_str,
                "probes": probe_reports,
            },
            anomalies=anomalies,
            artifact_path=chain_png_str or first_wav,
            artifacts=ArtifactBundle(
                wav_path=first_wav,
                json_path=str(events_file),
                png_path=chain_png_str,
            ),
        )

    @mcp.tool()
    def compare_probes(
        probe_a: str,
        probe_b: str,
        wav_a: str | None = None,
        wav_b: str | None = None,
        render_diff_spectrogram: bool = True,
        freq_scale: str = "log",
        n_fft: int = 4096,
        max_fr_deviation_warn_db: float = 1.5,
        max_lag_s: float = 1.0,
        auto_align: bool = True,
    ) -> LabResponse:
        """Compare two probes (A -> B): sub-sample auto-alignment, audible Null-Test, Welch FR, full-Nyquist OOB & diff spectrogram."""
        path_a = wav_a or (state.probes.last_captures.get(probe_a) or {}).get("wav_path")
        path_b = wav_b or (state.probes.last_captures.get(probe_b) or {}).get("wav_path")
        if not path_a or not path_b:
            return _probe_error(
                state,
                "MISSING_PROBE_CAPTURES",
                f"Both probes need captured WAVs (probe_a='{probe_a}': {path_a}, probe_b='{probe_b}': {path_b}).",
                hint="Run capture_probes() first or pass wav_a and wav_b explicitly.",
            )

        try:
            sig_a, sr_a = load_audio_file(path_a)
            sig_b, sr_b = load_audio_file(path_b)
            comp = compare_probe_captures(
                sig_a,
                sr_a,
                sig_b,
                sr_b,
                probe_a_id=probe_a,
                probe_b_id=probe_b,
                max_fr_deviation_warn_db=max_fr_deviation_warn_db,
                max_lag_s=max_lag_s,
                auto_align=auto_align,
            )
        except Exception as exc:
            return _probe_error(state, "COMPARE_PROBES_FAILED", str(exc))

        diff_png_str: str | None = None
        if render_diff_spectrogram:
            try:
                # Render difference spectrogram on the time-aligned pair (eliminates FIR/tap shift artifacts!)
                aligned_a = comp["aligned_a"]
                aligned_b = comp["aligned_b"]
                spec_a = compute_spectrogram_data(aligned_a, sr_a, n_fft=n_fft, window="bh7")[0]
                spec_b = compute_spectrogram_data(aligned_b, sr_b, n_fft=n_fft, window="bh7")[0]
                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
                diff_png = state.artifact_dir / f"diff_{probe_a}_vs_{probe_b}_{stamp}.png"
                render_probe_diff_spectrogram_png(
                    spec_a,
                    spec_b,
                    label_a=probe_a,
                    label_b=probe_b,
                    output_png=diff_png,
                    freq_scale=freq_scale,
                    tool_name="compare_probes",
                )
                diff_png_str = str(diff_png)
            except Exception as exc:
                comp["metrics"]["diff_spectrogram_error"] = str(exc)

        comp["metrics"]["diff_spectrogram_png"] = diff_png_str
        anoms = comp["anomalies"]
        status: Any = (
            "fail"
            if any(a.severity == "critical" for a in anoms)
            else ("warn" if any(a.severity == "warn" for a in anoms) else "ok")
        )
        return LabResponse(
            status=status,
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=max(sr_a, sr_b),
            source_mode=state.active_profile.source_mode,
            metrics=comp["metrics"],
            anomalies=anoms,
            artifact_path=diff_png_str or path_b,
            artifacts=ArtifactBundle(wav_path=path_b, png_path=diff_png_str),
        )

    @mcp.tool()
    def export_sdmp_header_template(
        language: str = "c",
        output_path: str | None = None,
    ) -> LabResponse:
        """Export a compile-ready 64-byte SDMP v1 lock-free POSIX SHM probe writer template ('c', 'swift', or 'rust') for embedding inside DSP engines."""
        p = state.active_profile
        try:
            tpl = generate_sdmp_header_template(language=language)
            written_path: str | None = None
            if output_path is not None:
                out_p = Path(output_path).expanduser().resolve()
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(tpl["template_code"], encoding="utf-8")
                written_path = str(out_p)
        except Exception as exc:
            return _probe_error(state, "EXPORT_SDMP_TEMPLATE_FAILED", str(exc))

        return LabResponse(
            status="ok",
            profile=p.name,
            backend="dsp_tap",
            sample_rate=p.sample_rate,
            source_mode=p.source_mode,
            metrics={**tpl, "written_path": written_path},
            anomalies=[],
            artifact_path=written_path,
        )
