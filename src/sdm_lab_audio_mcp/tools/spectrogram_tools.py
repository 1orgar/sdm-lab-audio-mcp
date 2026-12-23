"""Spectrogram, 1D Spectrum Overlay, THD Plot, 3D Spectrogram, and Analysis Dashboard MCP tools."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import numpy as np

from sdm_lab_audio_mcp.audio.capture import LabState, load_audio_file, save_artifacts
from sdm_lab_audio_mcp.audio.probes import (
    LINUX_TAP_TYPES,
    WINDOWS_TAP_TYPES,
    capture_single_probe,
    resolve_effective_source_type,
)
from sdm_lab_audio_mcp.dsp.glitches import detect_glitches as _detect_glitches
from sdm_lab_audio_mcp.dsp.plots import (
    render_3d_spectrogram_png,
    render_analysis_dashboard_png,
    render_spectrum_overlay_png,
    render_thd_plot_png,
)
from sdm_lab_audio_mcp.dsp.probe_compare import align_pair_by_lag, estimate_latency_and_polarity
from sdm_lab_audio_mcp.dsp.spectrogram import (
    build_time_frequency_matrix,
    compute_spectrogram_data,
    render_multi_probe_spectrogram_png,
    render_spectrogram_png,
    resolve_db_range,
    slice_audio_window,
    summarize_spectrogram,
)
from sdm_lab_audio_mcp.models import Anomaly, ArtifactBundle, ErrorDetail, LabResponse


def _spec_error(state: LabState, code: str, message: str, hint: str | None = None) -> LabResponse:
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


def _resolve_single_source(
    state: LabState,
    probe_id: str | None,
    wav_path: str | None,
    duration_s: float,
    capture_fresh: bool,
    prefix: str,
) -> tuple[np.ndarray, int, str | None, str, Any, float]:
    """Load or capture a single audio source -> (samples, sr, wav_path, label, backend, cal_offset)."""
    p = state.active_profile
    cal_offset = p.calibration_offset_db
    label = probe_id or p.name
    backend_label: Any = p.backend

    if wav_path is not None:
        samples, sr = load_audio_file(wav_path)
        return samples, sr, wav_path, label, backend_label, cal_offset

    if probe_id is not None:
        probe = state.probes.get(probe_id)
        cal_offset = probe.calibration_offset_db
        label = f"{probe.probe_id} ({probe.stage})"
        eff_st = resolve_effective_source_type(probe.source_type)
        if eff_st == "e1da_adc":
            backend_label = "e1da"
        elif eff_st.startswith("coreaudio_") and eff_st != "coreaudio_input":
            backend_label = "coreaudio_tap"
        elif eff_st in LINUX_TAP_TYPES:
            backend_label = "linux_tap"
        elif eff_st in WINDOWS_TAP_TYPES:
            backend_label = "windows_tap"
        elif eff_st.startswith("dsp_tap_"):
            backend_label = "dsp_tap"
        elif eff_st in ("http_stream", "sdm_ctl_remote"):
            backend_label = "network_probe"
        else:
            backend_label = "loopback"
        last_entry = state.probes.last_captures.get(probe_id)
        if not capture_fresh and last_entry and last_entry.get("wav_path"):
            source_wav = str(last_entry["wav_path"])
            samples, sr = load_audio_file(source_wav)
            return samples, sr, source_wav, label, backend_label, cal_offset
        samples, sr = capture_single_probe(probe, duration_s=duration_s, artifact_dir=state.artifact_dir)
        saved = save_artifacts(samples, sample_rate=sr, artifact_dir=state.artifact_dir, prefix=f"{prefix}_{probe.probe_id}")
        return samples, sr, saved.wav_path, label, backend_label, cal_offset

    if not capture_fresh and state.last_artifact_wav is not None:
        samples, sr = load_audio_file(state.last_artifact_wav)
        return samples, sr, state.last_artifact_wav, label, backend_label, cal_offset

    samples, sr = state.get_backend().capture(duration_s=duration_s)
    saved = save_artifacts(samples, sample_rate=sr, artifact_dir=state.artifact_dir, prefix=f"{prefix}_{p.name}")
    state.last_artifact_wav = saved.wav_path
    return samples, sr, saved.wav_path, label, backend_label, cal_offset


def _resolve_multi_sources(
    state: LabState,
    probe_ids: list[str] | None,
    probe_wavs: dict[str, str] | None,
) -> list[tuple[str, str, str, float]]:
    """Collect (probe_id, stage, wav_path, cal_offset) for chain visualization tools."""
    entries: list[tuple[str, str, str, float]] = []
    if probe_wavs:
        for pid, wpath in probe_wavs.items():
            stage = "custom"
            cal = 0.0
            try:
                pr = state.probes.get(pid)
                stage = pr.stage
                cal = pr.calibration_offset_db
            except KeyError:
                pass
            entries.append((pid, stage, wpath, cal))
    else:
        ordered = state.probes.list_ordered(probe_ids=probe_ids, enabled_only=False)
        for pr in ordered:
            last = state.probes.last_captures.get(pr.probe_id)
            if last and last.get("wav_path"):
                entries.append((pr.probe_id, pr.stage, str(last["wav_path"]), pr.calibration_offset_db))
    return entries


def register_spectrogram_tools(mcp: Any, state: LabState) -> None:
    """Register spectrogram, spectrum overlay, THD plot, 3D spectrogram, and diagnostic dashboard tools."""

    @mcp.tool()
    def capture_spectrogram(
        probe_id: str | None = None,
        wav_path: str | None = None,
        duration_s: float = 2.0,
        capture_fresh: bool = False,
        start_s: float | None = None,
        end_s: float | None = None,
        n_fft: int = 4096,
        hop_length: int | None = None,
        window: str = "bh7",
        freq_scale: str = "log",
        freq_min_hz: float | None = None,
        freq_max_hz: float | None = None,
        db_range_min: float | str = -140.0,
        db_range_max: float = 0.0,
        channel_mode: str = "mono_mix",
        annotate_glitches: bool = True,
        save_npz: bool = False,
        include_time_grid: bool = False,
        time_grid_step_ms: float = 100.0,
    ) -> LabResponse:
        """Capture or load audio (with optional [start_s, end_s] time slice) and render a calibrated spectrogram PNG + NFFT-invariant band stats (+ optional 2D time-band grid)."""
        p = state.active_profile
        try:
            samples, sr, source_wav, label, backend_label, cal_offset = _resolve_single_source(
                state, probe_id, wav_path, duration_s, capture_fresh, prefix="spec"
            )
            samples = slice_audio_window(samples, sr, start_s=start_s, end_s=end_s)
        except Exception as exc:
            return _spec_error(
                state,
                code="SPECTROGRAM_SOURCE_FAILED",
                message=str(exc),
                hint="Attach a probe via attach_probe(), pass wav_path, or capture a buffer first.",
            )

        freq_range: tuple[float, float] | None = None
        if freq_min_hz is not None or freq_max_hz is not None:
            f_lo = freq_min_hz if freq_min_hz is not None else (20.0 if freq_scale == "log" else 0.0)
            f_hi = freq_max_hz if freq_max_hz is not None else (sr * 0.5)
            freq_range = (f_lo, f_hi)

        try:
            specs = compute_spectrogram_data(
                samples,
                sample_rate=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                channel_mode=channel_mode,
                calibration_offset_db=cal_offset,
            )
            vmin, vmax = resolve_db_range(specs, db_range_min, db_range_max)
            markers: list[tuple[float, str]] = []
            if annotate_glitches and samples.shape[0] > 64:
                gl = _detect_glitches(samples, sample_rate=sr, top_n=12)
                for a in gl["anomalies"]:
                    if a.timestamp_s is not None:
                        markers.append((a.timestamp_s, a.kind))

            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            safe_name = (probe_id or p.name).replace("/", "_").replace(" ", "_")
            png_path = state.artifact_dir / f"spectrogram_{safe_name}_{stamp}.png"
            render_spectrogram_png(
                specs,
                output_png=png_path,
                title=label,
                freq_scale=freq_scale,
                freq_range_hz=freq_range,
                db_range=(vmin, vmax),
                event_markers=markers,
                tool_name="capture_spectrogram",
            )

            npz_path_str: str | None = None
            if save_npz:
                npz_path = state.artifact_dir / f"spectrogram_{safe_name}_{stamp}.npz"
                np.savez_compressed(
                    str(npz_path),
                    times=specs[0].times,
                    freqs=specs[0].freqs,
                    mag_db=specs[0].mag_db.astype(np.float32),
                )
                npz_path_str = str(npz_path)

            summaries = []
            anomalies: list[Anomaly] = []
            for sp in specs:
                s, a_list = summarize_spectrogram(sp, freq_range_hz=freq_range)
                summaries.append(s)
                for a in a_list:
                    a.probe_id = probe_id
                    anomalies.append(a)

            primary_summary = summaries[0]
            metrics: dict[str, Any] = {
                **primary_summary,
                "freq_scale": freq_scale,
                "db_range": [vmin, vmax],
                "time_slice_s": [start_s, end_s] if (start_s is not None or end_s is not None) else None,
                "annotated_markers_count": len(markers),
                "spectrogram_png_path": str(png_path),
                "per_channel": summaries if len(summaries) > 1 else None,
            }
            if include_time_grid:
                tf_grid, tf_anoms = build_time_frequency_matrix(
                    samples,
                    sample_rate=sr,
                    step_ms=time_grid_step_ms,
                    window=window,
                    calibration_offset_db=cal_offset,
                )
                metrics["time_frequency_matrix"] = tf_grid
                for a in tf_anoms:
                    a.probe_id = probe_id
                    anomalies.append(a)
            json_path = state.artifact_dir / f"spectrogram_{safe_name}_{stamp}.json"
            json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

            if probe_id is not None:
                prev = state.probes.last_captures.get(probe_id, {})
                state.probes.last_captures[probe_id] = {
                    **prev,
                    "wav_path": source_wav,
                    "png_path": str(png_path),
                    "sample_rate": sr,
                }
        except Exception as exc:
            return _spec_error(state, code="SPECTROGRAM_RENDER_FAILED", message=str(exc))

        status: Any = (
            "fail"
            if any(a.severity == "critical" for a in anomalies)
            else ("warn" if any(a.severity == "warn" for a in anomalies) else "ok")
        )
        return LabResponse(
            status=status,
            profile=p.name,
            backend=backend_label,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=metrics,
            anomalies=anomalies,
            artifact_path=str(png_path),
            artifacts=ArtifactBundle(
                wav_path=source_wav,
                npz_path=npz_path_str,
                json_path=str(json_path),
                png_path=str(png_path),
            ),
        )

    @mcp.tool()
    def render_chain_spectrograms(
        probe_ids: list[str] | None = None,
        probe_wavs: dict[str, str] | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
        auto_align: bool = False,
        max_lag_s: float = 1.0,
        n_fft: int = 4096,
        window: str = "bh7",
        freq_scale: str = "log",
        freq_min_hz: float | None = None,
        freq_max_hz: float | None = None,
        db_range_min: float | str = -140.0,
        db_range_max: float = 0.0,
        title: str = "Audio Chain Multi-Probe Spectrograms",
    ) -> LabResponse:
        """Render an aligned stacked spectrogram PNG across connected probes (supports [start_s, end_s] slicing & auto_align)."""
        entries = _resolve_multi_sources(state, probe_ids, probe_wavs)
        if not entries:
            return _spec_error(
                state,
                code="NO_PROBE_WAVS",
                message="No probe captures available to render chain spectrograms.",
                hint="Run capture_probes() first or pass probe_wavs={'stage1': '/path/a.wav', ...}.",
            )

        freq_range: tuple[float, float] | None = None
        if freq_min_hz is not None or freq_max_hz is not None:
            freq_range = (
                freq_min_hz if freq_min_hz is not None else (20.0 if freq_scale == "log" else 0.0),
                freq_max_hz if freq_max_hz is not None else 10_000_000.0,
            )

        loaded: list[tuple[str, str, str, float, np.ndarray, int]] = []
        try:
            for pid, stage, wpath, cal in entries:
                audio, sr = load_audio_file(wpath)
                loaded.append((pid, stage, wpath, cal, audio, sr))

            # Optional cross-correlation alignment of all later stages relative to Stage #1
            aligned_lags_ms: dict[str, float] = {}
            if auto_align and len(loaded) >= 2:
                ref_audio, ref_sr = loaded[0][4], loaded[0][5]
                aligned_lags_ms[loaded[0][0]] = 0.0
                new_loaded = [loaded[0]]
                for pid, stage, wpath, cal, audio, sr in loaded[1:]:
                    lag_ms, corr, _ = estimate_latency_and_polarity(
                        ref_audio, ref_sr, audio, sr, max_lag_s=max_lag_s
                    )
                    aligned_lags_ms[pid] = round(lag_ms, 3)
                    if abs(corr) > 0.15 and abs(lag_ms) > 0.05:
                        _, aligned_b = align_pair_by_lag(ref_audio, ref_sr, audio, sr, lag_ms=lag_ms)
                        new_loaded.append((pid, stage, wpath, cal, aligned_b, sr))
                    else:
                        new_loaded.append((pid, stage, wpath, cal, audio, sr))
                loaded = new_loaded

            chain_specs: list[tuple[str, str, Any]] = []
            per_probe_stats: list[dict[str, Any]] = []
            anomalies: list[Anomaly] = []
            max_sr = state.active_profile.sample_rate

            for pid, stage, wpath, cal, audio, sr in loaded:
                sliced = slice_audio_window(audio, sr, start_s=start_s, end_s=end_s)
                max_sr = max(max_sr, sr)
                sp = compute_spectrogram_data(
                    sliced,
                    sample_rate=sr,
                    n_fft=n_fft,
                    window=window,
                    channel_mode="mono_mix",
                    calibration_offset_db=cal,
                )[0]
                chain_specs.append((pid, stage, sp))
                summ, a_list = summarize_spectrogram(sp, freq_range_hz=freq_range)
                per_probe_stats.append(
                    {
                        "probe_id": pid,
                        "stage": stage,
                        "wav_path": wpath,
                        "sample_rate": sr,
                        "aligned_lag_ms": aligned_lags_ms.get(pid),
                        "peak_dbfs": summ["peak_dbfs"],
                        "peak_freq_hz": summ["peak_freq_hz"],
                        "median_floor_dbfs": summ["median_floor_dbfs"],
                        "dynamic_range_db": summ["dynamic_range_db"],
                        "band_stats": summ["band_stats"],
                    }
                )
                for a in a_list:
                    a.probe_id = pid
                    anomalies.append(a)

            vmin, vmax = resolve_db_range([s for _, _, s in chain_specs], db_range_min, db_range_max)
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            png_path = state.artifact_dir / f"chain_spectrograms_{stamp}.png"
            render_multi_probe_spectrogram_png(
                chain_specs,
                output_png=png_path,
                suptitle=title,
                freq_scale=freq_scale,
                freq_range_hz=freq_range,
                db_range=(vmin, vmax),
                tool_name="render_chain_spectrograms",
            )
        except Exception as exc:
            return _spec_error(state, code="CHAIN_SPECTROGRAM_FAILED", message=str(exc))

        status: Any = (
            "fail"
            if any(a.severity == "critical" for a in anomalies)
            else ("warn" if any(a.severity == "warn" for a in anomalies) else "ok")
        )
        return LabResponse(
            status=status,
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=max_sr,
            source_mode=state.active_profile.source_mode,
            metrics={
                "probe_count": len(per_probe_stats),
                "freq_scale": freq_scale,
                "db_range": [vmin, vmax],
                "auto_aligned": auto_align,
                "time_slice_s": [start_s, end_s] if (start_s is not None or end_s is not None) else None,
                "chain_spectrogram_png": str(png_path),
                "probes": per_probe_stats,
            },
            anomalies=anomalies,
            artifact_path=str(png_path),
            artifacts=ArtifactBundle(png_path=str(png_path)),
        )

    @mcp.tool()
    def render_spectrum_overlay(
        probe_ids: list[str] | None = None,
        probe_wavs: dict[str, str] | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
        unit: str = "dbfs_rt_hz",
        freq_scale: str = "log",
        n_fft: int = 65536,
        freq_min_hz: float | None = None,
        freq_max_hz: float | None = None,
        db_range_min: float | None = None,
        db_range_max: float | None = None,
        passband_inset: bool = True,
        title: str = "Multi-Probe 1D Welch PSD Overlay",
    ) -> LabResponse:
        """Render overlaid calibrated 1D Welch PSD curves (dBFS or dBFS/√Hz) for multiple probes + 0–22 kHz passband flatness inset."""
        entries = _resolve_multi_sources(state, probe_ids, probe_wavs)
        if not entries:
            return _spec_error(
                state,
                code="NO_PROBE_WAVS",
                message="No probe captures available for spectrum overlay.",
                hint="Run capture_probes() first or pass probe_wavs={'stage1': '/path/a.wav', ...}.",
            )

        freq_range: tuple[float, float] | None = None
        if freq_min_hz is not None or freq_max_hz is not None:
            freq_range = (
                freq_min_hz if freq_min_hz is not None else (20.0 if freq_scale == "log" else 0.0),
                freq_max_hz if freq_max_hz is not None else 10_000_000.0,
            )
        db_range = (
            (db_range_min if db_range_min is not None else -210.0, db_range_max if db_range_max is not None else 5.0)
            if (db_range_min is not None or db_range_max is not None)
            else None
        )

        try:
            signals: list[tuple[str, np.ndarray, int]] = []
            max_sr = state.active_profile.sample_rate
            for pid, stage, wpath, _ in entries:
                audio, sr = load_audio_file(wpath)
                sliced = slice_audio_window(audio, sr, start_s=start_s, end_s=end_s)
                signals.append((f"{pid} ({stage})", sliced, sr))
                max_sr = max(max_sr, sr)

            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            png_path = state.artifact_dir / f"spectrum_overlay_{stamp}.png"
            _, summary = render_spectrum_overlay_png(
                signals,
                output_png=png_path,
                title=title,
                unit=unit,
                freq_scale=freq_scale,
                n_fft=n_fft,
                freq_range_hz=freq_range,
                db_range=db_range,
                passband_inset=passband_inset,
                tool_name="render_spectrum_overlay",
            )
        except Exception as exc:
            return _spec_error(state, code="SPECTRUM_OVERLAY_FAILED", message=str(exc))

        return LabResponse(
            status="ok",
            profile=state.active_profile.name,
            backend="multi_probe",
            sample_rate=max_sr,
            source_mode=state.active_profile.source_mode,
            metrics={**summary, "spectrum_overlay_png": str(png_path)},
            anomalies=[],
            artifact_path=str(png_path),
            artifacts=ArtifactBundle(png_path=str(png_path)),
        )

    @mcp.tool()
    def render_thd_plot(
        probe_id: str | None = None,
        wav_path: str | None = None,
        duration_s: float = 2.0,
        capture_fresh: bool = False,
        start_s: float | None = None,
        end_s: float | None = None,
        expected_freq_hz: float | None = None,
        max_harmonics: int = 10,
        window: str = "bh7",
        freq_scale: str = "log",
        title: str | None = None,
    ) -> LabResponse:
        """Render a 3-panel THD diagnostic plot (annotated BH7 spectrum H1..H10, harmonic bar chart + scorecard, cumulative noise RMS)."""
        p = state.active_profile
        try:
            samples, sr, source_wav, label, backend_label, cal_offset = _resolve_single_source(
                state, probe_id, wav_path, duration_s, capture_fresh, prefix="thd"
            )
            samples = slice_audio_window(samples, sr, start_s=start_s, end_s=end_s)
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            safe_name = (probe_id or p.name).replace("/", "_").replace(" ", "_")
            png_path = state.artifact_dir / f"thd_plot_{safe_name}_{stamp}.png"
            _, sine_res = render_thd_plot_png(
                samples,
                sample_rate=sr,
                output_png=png_path,
                title=title or f"THD & Harmonics Analysis — {label}",
                expected_freq_hz=expected_freq_hz,
                audio_band_hz=p.audio_band_hz,
                max_harmonics=max_harmonics,
                window=window,
                freq_scale=freq_scale,
                calibration_offset_db=cal_offset,
                tool_name="render_thd_plot",
            )
        except Exception as exc:
            return _spec_error(state, code="THD_PLOT_FAILED", message=str(exc))

        anoms = sine_res["anomalies"]
        status: Any = (
            "fail"
            if any(a.severity == "critical" for a in anoms)
            else ("warn" if any(a.severity == "warn" for a in anoms) else "ok")
        )
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=backend_label,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics={**sine_res["metrics"], "thd_plot_png": str(png_path)},
            anomalies=anoms,
            artifact_path=str(png_path),
            artifacts=ArtifactBundle(wav_path=source_wav, png_path=str(png_path)),
        )

    @mcp.tool()
    def render_3d_spectrogram(
        probe_id: str | None = None,
        wav_path: str | None = None,
        duration_s: float = 2.0,
        capture_fresh: bool = False,
        start_s: float | None = None,
        end_s: float | None = None,
        n_fft: int = 4096,
        window: str = "bh7",
        freq_scale: str = "log",
        freq_min_hz: float | None = None,
        freq_max_hz: float | None = None,
        db_range_min: float | str = -140.0,
        db_range_max: float = 0.0,
        elev: float = 32.0,
        azim: float = -55.0,
        cmap: str = "magma",
        title: str | None = None,
    ) -> LabResponse:
        """Render a 3D surface/waterfall spectrogram (Time × Frequency × dBFS) with tool signature."""
        p = state.active_profile
        try:
            samples, sr, source_wav, label, backend_label, cal_offset = _resolve_single_source(
                state, probe_id, wav_path, duration_s, capture_fresh, prefix="spec3d"
            )
            samples = slice_audio_window(samples, sr, start_s=start_s, end_s=end_s)
            freq_range: tuple[float, float] | None = None
            if freq_min_hz is not None or freq_max_hz is not None:
                freq_range = (
                    freq_min_hz if freq_min_hz is not None else (20.0 if freq_scale == "log" else 0.0),
                    freq_max_hz if freq_max_hz is not None else (sr * 0.5),
                )
            specs = compute_spectrogram_data(
                samples,
                sample_rate=sr,
                n_fft=n_fft,
                window=window,
                channel_mode="mono_mix",
                calibration_offset_db=cal_offset,
            )
            vmin, vmax = resolve_db_range(specs, db_range_min, db_range_max)
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            safe_name = (probe_id or p.name).replace("/", "_").replace(" ", "_")
            png_path = state.artifact_dir / f"spectrogram_3d_{safe_name}_{stamp}.png"
            render_3d_spectrogram_png(
                specs[0],
                output_png=png_path,
                title=title or f"3D Spectrogram — {label}",
                freq_scale=freq_scale,
                freq_range_hz=freq_range,
                db_range=(vmin, vmax),
                elev=elev,
                azim=azim,
                cmap=cmap,
                tool_name="render_3d_spectrogram",
            )
            summ, anoms = summarize_spectrogram(specs[0], freq_range_hz=freq_range)
        except Exception as exc:
            return _spec_error(state, code="SPEC3D_RENDER_FAILED", message=str(exc))

        status: Any = (
            "fail"
            if any(a.severity == "critical" for a in anoms)
            else ("warn" if any(a.severity == "warn" for a in anoms) else "ok")
        )
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=backend_label,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics={
                **summ,
                "freq_scale": freq_scale,
                "db_range": [vmin, vmax],
                "view_angles": {"elev": elev, "azim": azim},
                "spectrogram_3d_png": str(png_path),
            },
            anomalies=anoms,
            artifact_path=str(png_path),
            artifacts=ArtifactBundle(wav_path=source_wav, png_path=str(png_path)),
        )

    @mcp.tool()
    def render_analysis_dashboard(
        plot_type: str = "full_dashboard",
        probe_id: str | None = None,
        wav_path: str | None = None,
        duration_s: float = 2.0,
        capture_fresh: bool = False,
        start_s: float | None = None,
        end_s: float | None = None,
        imd_mode: str = "ccif",
        expected_freq_hz: float | None = None,
        title: str | None = None,
    ) -> LabResponse:
        """Render specialized audio engineering charts: 'full_dashboard', 'waveform_dynamics', 'phase_lissajous', 'imd_plot', or 'modulator_dashboard'."""
        p = state.active_profile
        valid_types = {
            "full_dashboard",
            "waveform_dynamics",
            "phase_lissajous",
            "imd_plot",
            "modulator_dashboard",
        }
        ptype = plot_type.lower().strip()
        if ptype not in valid_types:
            return _spec_error(
                state,
                code="INVALID_PLOT_TYPE",
                message=f"Unsupported plot_type '{plot_type}'. Choose one of {sorted(valid_types)}.",
            )

        try:
            samples, sr, source_wav, label, backend_label, cal_offset = _resolve_single_source(
                state, probe_id, wav_path, duration_s, capture_fresh, prefix=ptype
            )
            samples = slice_audio_window(samples, sr, start_s=start_s, end_s=end_s)
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            safe_name = (probe_id or p.name).replace("/", "_").replace(" ", "_")
            png_path = state.artifact_dir / f"dashboard_{ptype}_{safe_name}_{stamp}.png"
            _, meta = render_analysis_dashboard_png(
                samples,
                sample_rate=sr,
                output_png=png_path,
                plot_type=ptype,
                title=title or f"{label}",
                imd_mode=imd_mode,
                expected_freq_hz=expected_freq_hz,
                calibration_offset_db=cal_offset,
                tool_name=f"render_analysis_dashboard:{ptype}",
            )
        except Exception as exc:
            return _spec_error(state, code="DASHBOARD_RENDER_FAILED", message=str(exc))

        return LabResponse(
            status="ok",
            profile=probe_id or p.name,
            backend=backend_label,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics={**meta, "dashboard_png": str(png_path)},
            anomalies=[],
            artifact_path=str(png_path),
            artifacts=ArtifactBundle(wav_path=source_wav, png_path=str(png_path)),
        )

    @mcp.tool()
    def query_time_frequency_matrix(
        probe_id: str | None = None,
        wav_path: str | None = None,
        duration_s: float = 2.0,
        capture_fresh: bool = False,
        start_s: float | None = None,
        end_s: float | None = None,
        step_ms: float = 100.0,
        bands_hz: list[list[Any]] | None = None,
        unit: str = "integrated_dbfs",
        max_time_steps: int = 50,
        burst_threshold_db: float = 12.0,
        expected_freq_hz: float | None = None,
        n_fft: int | None = None,
        window: str = "bh7",
        include_ridge_tracker: bool = True,
    ) -> LabResponse:
        """Query a compact LLM-friendly 2D Time x Frequency matrix (~2 KB JSON), fine-STFT transient burst detector, & local SINAD/THD ridge tracker."""
        p = state.active_profile
        try:
            samples, sr, source_wav, _, backend_label, cal_offset = _resolve_single_source(
                state, probe_id, wav_path, duration_s, capture_fresh, prefix="tfmat"
            )
            samples = slice_audio_window(samples, sr, start_s=start_s, end_s=end_s)
            parsed_bands: list[tuple[str, float, float]] | None = None
            if bands_hz is not None:
                parsed_bands = []
                for idx, entry in enumerate(bands_hz):
                    if len(entry) == 3:
                        parsed_bands.append((str(entry[0]), float(entry[1]), float(entry[2])))
                    elif len(entry) == 2:
                        lo_b, hi_b = float(entry[0]), float(entry[1])
                        parsed_bands.append((f"band_{idx}_{int(lo_b)}_{int(hi_b)}Hz", lo_b, hi_b))
                    else:
                        raise ValueError(f"Each bands_hz entry must be [name, lo_hz, hi_hz] or [lo_hz, hi_hz], got {entry}")

            tf_res, anoms = build_time_frequency_matrix(
                samples,
                sample_rate=sr,
                step_ms=step_ms,
                bands_hz=parsed_bands,
                unit=unit,
                max_time_steps=max_time_steps,
                burst_threshold_db=burst_threshold_db,
                expected_freq_hz=expected_freq_hz,
                n_fft=n_fft,
                window=window,
                calibration_offset_db=cal_offset,
                include_ridge_tracker=include_ridge_tracker,
            )
            for a in anoms:
                a.probe_id = probe_id
        except Exception as exc:
            return _spec_error(state, code="TF_MATRIX_FAILED", message=str(exc))

        status: Any = (
            "fail"
            if any(a.severity == "critical" for a in anoms)
            else ("warn" if any(a.severity == "warn" for a in anoms) else "ok")
        )
        return LabResponse(
            status=status,
            profile=probe_id or p.name,
            backend=backend_label,
            sample_rate=sr,
            source_mode=p.source_mode,
            metrics=tf_res,
            anomalies=anoms,
            artifact_path=source_wav,
            artifacts=ArtifactBundle(wav_path=source_wav),
        )
