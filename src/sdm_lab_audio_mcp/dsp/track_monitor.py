"""Live Music.app track monitoring: energy segmentation, true peak, crest factor, spectral tilt."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import resample_poly

from sdm_lab_audio_mcp.dsp.glitches import detect_digital_clipping, detect_glitches
from sdm_lab_audio_mcp.dsp.windowing import compute_rfft_spectrum, ensure_2d, linear_to_db
from sdm_lab_audio_mcp.models import Anomaly, CoreAudioEvent, TrackSegment


def compute_true_peak_dbtp(signal: np.ndarray, oversample: int = 4) -> tuple[float, int]:
    """Estimate ITU-R BS.1770-style True Peak (dBTP) via 4x polyphase oversampling.

    Returns (max_true_peak_dbtp, isp_over_count_above_0dbtp).
    """
    arr = ensure_2d(signal)
    n_samples = arr.shape[0]
    if n_samples == 0:
        return -240.0, 0

    # Process in chunks to keep memory bounded on long 192 kHz sessions
    chunk_size = 262_144
    max_tp = 0.0
    isp_overs = 0
    for start in range(0, n_samples, chunk_size):
        chunk = arr[start : start + chunk_size]
        if chunk.shape[0] < 8:
            os_chunk = chunk
        else:
            os_chunk = resample_poly(chunk, oversample, 1, axis=0)
        abs_os = np.abs(os_chunk)
        local_max = float(np.max(abs_os))
        if local_max > max_tp:
            max_tp = local_max
        isp_overs += int(np.count_nonzero(abs_os > 1.0))

    return linear_to_db(max_tp), isp_overs


def compute_spectral_tilt_and_oob(
    segment: np.ndarray,
    sample_rate: float,
    tilt_band_hz: tuple[float, float] = (100.0, 16000.0),
) -> tuple[float | None, float | None]:
    """Compute spectral tilt (dB/decade) over audio band and ultrasonic OOB energy ratio (dB)."""
    arr = ensure_2d(segment)
    # Mono sum for spectral shape summary
    mono = np.mean(arr, axis=1)
    n = mono.shape[0]
    if n < 256:
        return None, None

    # Use Welch-like averaging over up to 16 non-overlapping 8192-sample frames for stationary tilt
    seg_len = min(8192, 1 << int(np.floor(np.log2(n))))
    if seg_len < 256:
        seg_len = n
    n_blocks = max(1, min(16, n // seg_len))
    step = max(1, (n - seg_len) // max(1, n_blocks - 1)) if n_blocks > 1 else seg_len

    acc_power: np.ndarray | None = None
    freqs: np.ndarray | None = None
    for b in range(n_blocks):
        s = b * step
        blk = mono[s : s + seg_len]
        if blk.shape[0] < seg_len:
            break
        spec = compute_rfft_spectrum(blk, sample_rate, window="hann", remove_dc=True)
        freqs = spec.freqs
        if acc_power is None:
            acc_power = spec.power_rms.copy()
        else:
            acc_power += spec.power_rms

    if acc_power is None or freqs is None:
        return None, None

    avg_power = acc_power / float(n_blocks)
    nyquist = sample_rate * 0.5

    # Spectral tilt via log-spaced octave/third-octave bin averaging to avoid high-freq bin density bias
    f_lo = max(tilt_band_hz[0], freqs[1] if freqs.shape[0] > 1 else 20.0)
    f_hi = min(tilt_band_hz[1], nyquist * 0.92)
    tilt_db_per_dec: float | None = None
    if f_hi > f_lo * 2.0:
        edges = np.geomspace(f_lo, f_hi, 17)
        x_log: list[float] = []
        y_db: list[float] = []
        for e0, e1 in zip(edges[:-1], edges[1:], strict=True):
            m = (freqs >= e0) & (freqs < e1)
            if np.any(m):
                bw = max(e1 - e0, 1e-6)
                # PSD in band (power per Hz)
                psd = float(np.sum(avg_power[m])) / bw
                if psd > 1e-22:
                    x_log.append(float(np.log10(np.sqrt(e0 * e1))))
                    y_db.append(float(10.0 * np.log10(psd)))
        if len(x_log) >= 3:
            slope, _ = np.polyfit(np.array(x_log), np.array(y_db), 1)
            tilt_db_per_dec = round(float(slope), 2)

    # Ultrasonic OOB energy ratio (> 22 kHz relative to 20 Hz - 20 kHz)
    oob_ratio_db: float | None = None
    if nyquist > 26000.0:
        in_mask = (freqs >= 20.0) & (freqs <= 20000.0)
        oob_mask = (freqs >= 22000.0) & (freqs <= min(nyquist * 0.96, 180000.0))
        if np.any(in_mask) and np.any(oob_mask):
            p_in = float(np.sum(avg_power[in_mask]))
            p_oob = float(np.sum(avg_power[oob_mask]))
            if p_in > 1e-18:
                oob_ratio_db = round(float(10.0 * np.log10(max(p_oob, 1e-24) / p_in)), 2)

    return tilt_db_per_dec, oob_ratio_db


def _segment_by_energy_and_events(
    arr: np.ndarray,
    sample_rate: float,
    silence_threshold_dbfs: float = -65.0,
    min_segment_s: float = 0.25,
    events: list[CoreAudioEvent] | None = None,
) -> tuple[list[tuple[float, float, bool, str | None]], list[float]]:
    """Segment a live recording into active/silence intervals and return detected boundary times."""
    n_samples = arr.shape[0]
    sr = float(sample_rate)
    duration_s = n_samples / sr
    if duration_s <= 0:
        return [], []

    frame_s = 0.05  # 50 ms frame
    frame_n = max(16, int(round(sr * frame_s)))
    n_frames = max(1, n_samples // frame_n)
    trimmed = arr[: n_frames * frame_n]
    rms_per_frame = np.sqrt(
        np.mean(trimmed.reshape(n_frames, frame_n, arr.shape[1]) ** 2, axis=(1, 2))
    )
    rms_db = 20.0 * np.log10(np.maximum(rms_per_frame, 1e-12))
    is_silent_frame = rms_db < silence_threshold_dbfs

    # Build raw runs of silent vs active frames
    raw_runs: list[list[Any]] = []
    cur_state = bool(is_silent_frame[0])
    cur_start = 0
    for idx in range(1, n_frames):
        st = bool(is_silent_frame[idx])
        if st != cur_state:
            raw_runs.append([cur_start * frame_s, idx * frame_s, cur_state])
            cur_start = idx
            cur_state = st
    raw_runs.append([cur_start * frame_s, duration_s, cur_state])

    # Merge very short blips (< min_segment_s) into neighbors so transient pauses don't over-fragment
    merged: list[list[Any]] = []
    for run in raw_runs:
        dur = run[1] - run[0]
        if merged and dur < min_segment_s:
            merged[-1][1] = run[1]
        else:
            if merged and merged[-1][2] == run[2]:
                merged[-1][1] = run[1]
            else:
                merged.append(run)

    # Collect boundary timestamps from energy transitions AND CoreAudio/Music.app events
    boundary_set: list[float] = []
    for run in merged[1:]:
        boundary_set.append(float(run[0]))

    event_labels: list[tuple[float, str]] = []
    for ev in events or []:
        if 0.0 < ev.timestamp_s < duration_s and ev.event_type in (
            "track_changed",
            "sample_rate_changed",
            "player_state_changed",
        ):
            boundary_set.append(float(ev.timestamp_s))
            if ev.event_type == "track_changed" and ev.new_value is not None:
                event_labels.append((float(ev.timestamp_s), str(ev.new_value)))

    # Split active runs at explicit CoreAudio track/SR event timestamps (handles gapless transitions!)
    split_points = sorted(
        ev.timestamp_s
        for ev in (events or [])
        if 0.05 < ev.timestamp_s < duration_s - 0.05
        and ev.event_type in ("track_changed", "sample_rate_changed")
    )
    final_runs: list[tuple[float, float, bool, str | None]] = []
    for start_s, end_s, is_sil in merged:
        inner_splits = [t for t in split_points if start_s + min_segment_s < t < end_s - min_segment_s]
        pts = [start_s] + inner_splits + [end_s]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            # Find latest track label active at segment midpoint
            mid = 0.5 * (a + b)
            lbl = None
            for ev_t, ev_name in event_labels:
                if ev_t <= mid + 0.1:
                    lbl = ev_name
            final_runs.append((a, b, is_sil, lbl))

    # Deduplicate boundary timestamps within 0.1s
    dedup_boundaries: list[float] = []
    for b in sorted(boundary_set):
        if not dedup_boundaries or abs(b - dedup_boundaries[-1]) > 0.1:
            dedup_boundaries.append(round(b, 4))

    return final_runs, dedup_boundaries


def analyze_track_session(
    signal: np.ndarray,
    sample_rate: float,
    events: list[CoreAudioEvent] | None = None,
    silence_threshold_dbfs: float = -65.0,
    min_segment_s: float = 0.25,
    clip_sample_threshold: float = 0.999,
    max_segments_returned: int = 32,
) -> dict[str, Any]:
    """Analyze a live Music.app capture for dynamic metrics, segmentation, ISP clips, and transitions."""
    arr = ensure_2d(signal)
    n_samples, n_channels = arr.shape
    sr = float(sample_rate)
    duration_s = n_samples / sr
    ev_list = list(events or [])

    runs, boundaries = _segment_by_energy_and_events(
        arr,
        sample_rate=sr,
        silence_threshold_dbfs=silence_threshold_dbfs,
        min_segment_s=min_segment_s,
        events=ev_list,
    )

    # Glitch scan aware of track/SR boundaries (flags inter_track_click accurately)
    glitch_res = detect_glitches(
        arr,
        sample_rate=sr,
        boundary_timestamps_s=boundaries,
    )
    anomalies: list[Anomaly] = list(glitch_res["anomalies"])
    glitch_timestamps = [
        a.timestamp_s for a in anomalies if a.timestamp_s is not None and a.kind in ("click", "inter_track_click", "dc_jump")
    ]

    # Global clipping & True Peak metrics
    overall_rms = float(np.sqrt(np.mean(arr * arr)))
    overall_rms_dbfs = linear_to_db(overall_rms)
    overall_peak = float(np.max(np.abs(arr)))
    overall_peak_dbfs = linear_to_db(overall_peak)
    true_peak_dbtp, isp_over_count = compute_true_peak_dbtp(arr, oversample=4)
    clipped_samples, clip_events = detect_digital_clipping(arr)

    if clipped_samples > 0:
        anomalies.append(
            Anomaly(
                kind="clip",
                severity="critical",
                level_db=round(overall_peak_dbfs, 2),
                details=(
                    f"Hard digital clipping detected: {clipped_samples} clipped samples "
                    f"across {clip_events} run(s) (>=3 consecutive @ full scale or >1.0001 float)"
                ),
            )
        )
    if true_peak_dbtp > 0.0:
        anomalies.append(
            Anomaly(
                kind="inter_sample_over",
                severity="warn" if true_peak_dbtp < 0.5 else "critical",
                level_db=round(true_peak_dbtp, 2),
                details=(
                    f"Inter-sample True Peak over 0 dBTP: {true_peak_dbtp:+.2f} dBTP "
                    f"({isp_over_count} oversampled points > 1.0)"
                ),
            )
        )

    # Record SR-switch events as explicit anomalies/notes for visibility
    sr_switches = [e for e in ev_list if e.event_type == "sample_rate_changed"]
    for ev in sr_switches:
        anomalies.append(
            Anomaly(
                kind="sr_switch",
                severity="info",
                timestamp_s=round(ev.timestamp_s, 4),
                details=f"CoreAudio sample rate changed: {ev.old_value} -> {ev.new_value} Hz",
            )
        )

    # Analyze each segment
    segments: list[TrackSegment] = []
    active_durations: list[float] = []
    silence_durations: list[float] = []
    active_crests: list[float] = []
    active_tilts: list[float] = []
    active_oob_ratios: list[float] = []

    for idx, (s_s, e_s, is_sil, label) in enumerate(runs):
        i0 = max(0, int(round(s_s * sr)))
        i1 = min(n_samples, int(round(e_s * sr)))
        seg = arr[i0:i1]
        if seg.shape[0] == 0:
            continue

        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        seg_rms_db = linear_to_db(seg_rms)
        seg_peak = float(np.max(np.abs(seg)))
        seg_peak_db = linear_to_db(seg_peak)
        seg_tp_db, _ = compute_true_peak_dbtp(seg, oversample=4)
        crest_db = max(0.0, seg_peak_db - seg_rms_db) if not is_sil else 0.0

        tilt: float | None = None
        oob_ratio: float | None = None
        if not is_sil:
            tilt, oob_ratio = compute_spectral_tilt_and_oob(seg, sr)
            active_durations.append(e_s - s_s)
            active_crests.append(crest_db)
            if tilt is not None:
                active_tilts.append(tilt)
            if oob_ratio is not None:
                active_oob_ratios.append(oob_ratio)
        else:
            silence_durations.append(e_s - s_s)

        boundary_click = any(
            (abs(gt - s_s) <= 0.25 or abs(gt - e_s) <= 0.25) for gt in glitch_timestamps
        )

        segments.append(
            TrackSegment(
                index=idx,
                start_s=round(s_s, 3),
                end_s=round(e_s, 3),
                duration_s=round(e_s - s_s, 3),
                is_silence=is_sil,
                rms_dbfs=round(seg_rms_db, 2),
                peak_dbfs=round(seg_peak_db, 2),
                true_peak_dbtp=round(seg_tp_db, 2),
                crest_factor_db=round(crest_db, 2),
                spectral_tilt_db_per_dec=tilt,
                oob_energy_ratio_db=oob_ratio,
                boundary_click_detected=boundary_click,
                track_label=label,
            )
        )

    total_silence_s = float(sum(silence_durations))
    silence_ratio = total_silence_s / max(duration_s, 1e-9)

    overall_crest_db = (
        float(np.mean(active_crests))
        if active_crests
        else max(0.0, overall_peak_dbfs - overall_rms_dbfs)
    )
    mean_tilt = round(float(np.mean(active_tilts)), 2) if active_tilts else None
    max_oob_ratio = round(float(max(active_oob_ratios)), 2) if active_oob_ratios else None

    if max_oob_ratio is not None and max_oob_ratio > -20.0:
        anomalies.append(
            Anomaly(
                kind="high_oob_noise",
                severity="warn",
                level_db=max_oob_ratio,
                details=(
                    f"Elevated ultrasonic energy during music playback: "
                    f"OOB/in-band ratio = {max_oob_ratio:.1f} dB"
                ),
            )
        )

    return {
        "metrics": {
            "duration_s": round(duration_s, 4),
            "channels": n_channels,
            "rms_dbfs": round(overall_rms_dbfs, 2),
            "peak_dbfs": round(overall_peak_dbfs, 2),
            "true_peak_dbtp": round(true_peak_dbtp, 2),
            "crest_factor_db": round(overall_crest_db, 2),
            "clipped_samples": clipped_samples,
            "inter_sample_over_count": isp_over_count,
            "silence_ratio": round(silence_ratio, 4),
            "silence_duration_s": round(total_silence_s, 3),
            "spectral_tilt_db_per_dec": mean_tilt,
            "max_oob_energy_ratio_db": max_oob_ratio,
            "active_segment_count": sum(1 for s in segments if not s.is_silence),
            "silence_segment_count": sum(1 for s in segments if s.is_silence),
            "boundary_count": len(boundaries),
            "sr_switch_count": len(sr_switches),
            "glitch_counts": glitch_res["metrics"]["counts"],
            "segments": [s.model_dump() for s in segments[:max_segments_returned]],
        },
        "anomalies": anomalies,
    }
