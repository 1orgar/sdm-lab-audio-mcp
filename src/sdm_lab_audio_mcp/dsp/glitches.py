"""Glitch detection: clicks, phase discontinuities, DC jumps, mute dropouts, and inter-track clicks."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

from sdm_lab_audio_mcp.audio.dsd import (
    audit_dop_int32_container,
    demodulate_dsd_to_pcm,
    is_1bit_bipolar_dsd,
)
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d, linear_to_db
from sdm_lab_audio_mcp.models import Anomaly


def detect_digital_clipping(
    signal: np.ndarray,
    sample_ceiling: float = 0.999969,
    min_consecutive: int = 3,
    float_overshoot: float = 1.0001,
) -> tuple[int, int]:
    """Detect genuine hard digital clipping without false positives on legal -0.005 dBFS masters.

    Flags hard clipping ONLY when:
    - >= `min_consecutive` (default 3) consecutive samples reach `|x| >= 0.999969` (-0.00027 dBFS), OR
    - any float-domain sample exceeds `|x| > 1.0001`.

    Returns (clipped_sample_count, clip_event_count).
    """
    arr = ensure_2d(signal)
    abs_arr = np.abs(arr)
    total_clipped = 0
    total_events = 0

    for ch in range(arr.shape[1]):
        col = abs_arr[:, ch]
        over_float = col > float_overshoot
        flat_mask = col >= sample_ceiling

        clipped_mask = over_float.copy()
        # Find contiguous runs of flat_mask >= min_consecutive
        if np.any(flat_mask):
            padded = np.concatenate(([False], flat_mask, [False]))
            edges = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1)
            for s, e in zip(starts, ends, strict=True):
                if (e - s) >= min_consecutive:
                    clipped_mask[s:e] = True

        n_clip_ch = int(np.count_nonzero(clipped_mask))
        if n_clip_ch > 0:
            total_clipped += n_clip_ch
            # Count distinct clipping runs
            p_c = np.concatenate(([False], clipped_mask, [False]))
            total_events += int(np.count_nonzero(np.diff(p_c.astype(np.int8)) == 1))

    return total_clipped, total_events


def _classify_impulse_vs_phase(x: np.ndarray, idx: int, sr: float) -> tuple[str, float]:
    """Distinguish a transient click from a persistent phase discontinuity via local AR(4) prediction."""
    n = x.shape[0]
    pre_len = min(96, max(24, int(round(sr * 0.002))))
    post_check = min(24, max(8, int(round(sr * 0.0005))))

    if idx < pre_len + 8 or idx + post_check + 8 >= n:
        return "click", 0.0

    pre = x[idx - pre_len : idx - 2]
    pre_rms = float(np.sqrt(np.mean(pre * pre)))
    post = x[idx + 2 : idx + 2 + pre_len]
    post_rms = float(np.sqrt(np.mean(post * post)))

    # If signal is near-silent before or after, it's a click/pop rather than a phase break
    if pre_rms < 1e-3 or post_rms < 1e-3:
        return "click", 0.0

    # Fit AR(4) model on pre-window
    order = 4
    rows = pre.shape[0] - order
    if rows <= order + 2:
        return "click", 0.0

    X = np.column_stack([pre[order - k - 1 : pre.shape[0] - k - 1] for k in range(order)])
    y = pre[order:]
    # Ridge regularization for numerical stability on pure single-tone sines
    reg = 1e-8 * np.eye(order)
    try:
        a = np.linalg.solve(X.T @ X + reg, X.T @ y)
    except np.linalg.LinAlgError:
        return "click", 0.0

    # Check in-sample AR fit quality: only meaningful if signal is reasonably predictable (e.g., tonal/harmonic)
    pre_pred = X @ a
    pre_err_rms = float(np.sqrt(np.mean((y - pre_pred) ** 2)))
    fit_ratio = pre_err_rms / max(pre_rms, 1e-12)
    if fit_ratio > 0.25:
        return "click", 0.0

    # Free-run forecast from just before idx across the discontinuity into [idx+4 : idx+4+post_check]
    state = list(x[idx - 2 - order : idx - 2][::-1])  # [x[n-1], x[n-2], ...]
    forecast_steps = 6 + post_check
    preds = np.empty(forecast_steps, dtype=np.float64)
    for t in range(forecast_steps):
        nxt = float(np.dot(a, state[:order]))
        preds[t] = nxt
        state.insert(0, nxt)

    actual_post = x[idx + 4 : idx + 4 + post_check]
    pred_post = preds[6 : 6 + post_check]
    if actual_post.shape[0] != pred_post.shape[0]:
        return "click", 0.0

    post_err_rms = float(np.sqrt(np.mean((actual_post - pred_post) ** 2)))
    err_ratio = post_err_rms / max(pre_err_rms, pre_rms * 0.01, 1e-9)

    # A single-sample click returns to the predicted trajectory after 4 samples;
    # a phase jump / dropped samples stays off-trajectory with high persistent error.
    if post_err_rms > 0.15 * post_rms and err_ratio > 6.0:
        return "phase_discontinuity", float(err_ratio)
    return "click", float(err_ratio)


def detect_glitches(
    signal: np.ndarray,
    sample_rate: float,
    click_zscore: float = 10.0,
    min_click_delta: float = 0.008,
    dc_jump_threshold: float = 0.02,
    mute_threshold_dbfs: float = -85.0,
    mute_min_ms: float = 15.0,
    max_dropout_s: float = 1.5,
    cooldown_ms: float = 35.0,
    phase_jump_enabled: bool = True,
    boundary_timestamps_s: list[float] | None = None,
    boundary_window_s: float = 0.25,
    top_n: int = 25,
    detected_encoding: str = "pcm",
    dop_raw_int32: np.ndarray | None = None,
    dop_pcm_sample_rate: int | None = None,
    demod_cutoff_hz: float = 35000.0,
) -> dict[str, Any]:
    """Detect clicks, phase discontinuities, DC jumps, mute dropouts, inter-track clicks, and DoP/DSD integrity issues."""
    arr = ensure_2d(signal)
    sr_orig = float(sample_rate)
    orig_duration_s = arr.shape[0] / sr_orig

    anomalies: list[Anomaly] = []
    counts: dict[str, int] = {
        "click": 0,
        "inter_track_click": 0,
        "phase_discontinuity": 0,
        "dc_jump": 0,
        "mute_dropout": 0,
        "clip": 0,
        "dop_marker_discontinuity": 0,
        "dop_zero_word_corruption": 0,
        "dop_silence_pattern_dropout": 0,
    }

    # ------------------------------------------------------------------
    # 0. Native DoP container word-level integrity audit (0x05 <-> 0xFA)
    # ------------------------------------------------------------------
    dop_audit: dict[str, Any] | None = None
    if dop_raw_int32 is not None and dop_pcm_sample_rate is not None and dop_pcm_sample_rate > 0:
        dop_audit = audit_dop_int32_container(dop_raw_int32, int(dop_pcm_sample_rate))
        if dop_audit.get("is_dop"):
            for item in dop_audit.get("marker_discontinuities", []):
                counts["dop_marker_discontinuity"] += 1
                anomalies.append(
                    Anomaly(
                        kind="dop_marker_discontinuity",
                        severity="critical",
                        timestamp_s=round(float(item["timestamp_s"]), 5),
                        channel=int(item["channel"]),
                        details=(
                            f"DoP 0x05/0xFA alternation break on ch{item['channel']} at frame "
                            f"{item['frame_index']} ({item['timestamp_s']:.5f}s): "
                            f"observed {item['observed_marker']} ({item['run_frames']} frame(s))"
                        ),
                    )
                )
            for item in dop_audit.get("zero_word_corruptions", []):
                counts["dop_zero_word_corruption"] += 1
                anomalies.append(
                    Anomaly(
                        kind="dop_zero_word_corruption",
                        severity="critical",
                        timestamp_s=round(float(item["timestamp_s"]), 5),
                        channel=int(item["channel"]),
                        details=(
                            f"DoP zero PCM word (0x00000000) mid-stream on ch{item['channel']} at frame "
                            f"{item['frame_index']} ({item['timestamp_s']:.5f}s, {item['run_frames']} frame(s))"
                        ),
                    )
                )
            for item in dop_audit.get("silence_pattern_runs", []):
                counts["dop_silence_pattern_dropout"] += 1
                anomalies.append(
                    Anomaly(
                        kind="dop_silence_pattern_dropout",
                        severity="warn",
                        timestamp_s=round(float(item["timestamp_s"]), 5),
                        channel=int(item["channel"]),
                        details=(
                            f"Mid-stream DSD silence pattern {item['pattern']} on ch{item['channel']} at frame "
                            f"{item['frame_index']} ({item['timestamp_s']:.5f}s, {item['run_frames']} frames)"
                        ),
                    )
                )

    # ------------------------------------------------------------------
    # 0b. Linear-phase FIR demodulation (35 kHz, >140 dB @ >70 kHz) for 1-bit DSD/DoP
    # ------------------------------------------------------------------
    is_dsd = (
        detected_encoding in ("dop", "dsf", "dff", "dsd_u32", "dsd_u32_be", "dsd_u32_le")
        or (dop_audit is not None and bool(dop_audit.get("is_dop")))
        or is_1bit_bipolar_dsd(arr, sr_orig)
    )
    demodulated_for_glitch_scan = False
    demod_sr: int | None = None
    time_offset_s = 0.0
    if is_dsd:
        demod_arr, demod_sr = demodulate_dsd_to_pcm(
            arr,
            sample_rate_dsd=int(round(sr_orig)),
            cutoff_hz=demod_cutoff_hz,
        )
        # Trim FIR edge transient (~1.5 ms) so filter startup/tail never creates false clicks
        edge_n = min(demod_arr.shape[0] // 12, int(round(demod_sr * 0.002)))
        if demod_arr.shape[0] > 2 * edge_n + 64:
            arr = demod_arr[edge_n : demod_arr.shape[0] - edge_n]
            time_offset_s = edge_n / float(demod_sr)
        else:
            arr = demod_arr
        sr = float(demod_sr)
        demodulated_for_glitch_scan = True
    else:
        sr = sr_orig

    n_samples, n_channels = arr.shape
    duration_s = orig_duration_s
    boundaries = sorted(boundary_timestamps_s or [])

    max_abs_d1 = 0.0
    max_abs_d2 = 0.0
    total_clipped_samples = 0

    def _near_boundary(ts: float) -> float | None:
        for b in boundaries:
            if abs(ts - b) <= boundary_window_s:
                return b
        return None

    frame_len = max(64, int(round(sr * 0.025)))  # 25 ms local scale frame
    cooldown_samples = max(1, int(round(sr * cooldown_ms / 1000.0)))

    for ch in range(n_channels):
        x = arr[:, ch]

        # ------------------------------------------------------------------
        # 1. Click / sample-drop / phase-discontinuity scan via 1st & 2nd diff
        # ------------------------------------------------------------------
        if n_samples >= 16:
            d1 = np.abs(np.diff(x, n=1))
            d2 = np.abs(np.diff(x, n=2))
            max_abs_d1 = max(max_abs_d1, float(np.max(d1)))
            max_abs_d2 = max(max_abs_d2, float(np.max(d2)))
            n_d2 = d2.shape[0]
            n_frames = max(1, (n_d2 + frame_len - 1) // frame_len)
            pad = n_frames * frame_len - n_d2
            d2_padded = np.pad(d2, (0, pad), mode="edge").reshape(n_frames, frame_len)

            # Robust local scale per 25 ms frame (1.4826 * median(|d2 - med|), or 1.4826 * median(d2))
            frame_med = np.median(d2_padded, axis=1)
            # Smooth local scale across adjacent frames to handle sudden transitions fairly
            if n_frames >= 3:
                smooth_med = np.maximum(
                    frame_med,
                    np.median(
                        np.vstack(
                            [
                                np.roll(frame_med, 1),
                                frame_med,
                                np.roll(frame_med, -1),
                            ]
                        ),
                        axis=0,
                    ),
                )
            else:
                smooth_med = frame_med

            # Expand per-frame threshold back to sample level
            local_scale = np.repeat(np.maximum(smooth_med * 1.4826, 1e-6), frame_len)[:n_d2]
            threshold = np.maximum(local_scale * click_zscore, min_click_delta)
            hit_indices = np.flatnonzero(d2 > threshold)

            # Cluster nearby hits within cooldown_samples and take peak of each cluster
            if hit_indices.size > 0:
                splits = np.flatnonzero(np.diff(hit_indices) > cooldown_samples) + 1
                clusters = np.split(hit_indices, splits)
                for cluster in clusters:
                    best_i = int(cluster[int(np.argmax(d2[cluster]))])
                    sample_idx = best_i + 1  # center sample of 2nd diff
                    ts = sample_idx / sr + time_offset_s
                    spike_val = float(d2[best_i])
                    z_val = spike_val / float(local_scale[best_i])
                    spike_db = linear_to_db(spike_val)

                    near_b = _near_boundary(ts)
                    if near_b is not None:
                        kind = "inter_track_click"
                        details = (
                            f"Inter-track click on ch{ch} at {ts:.4f}s (near boundary {near_b:.3f}s): "
                            f"|d2|={spike_val:.4f} ({spike_db:.1f} dBFS, z={z_val:.1f})"
                        )
                    else:
                        if phase_jump_enabled:
                            kind, ar_ratio = _classify_impulse_vs_phase(x, sample_idx, sr)
                        else:
                            kind, ar_ratio = "click", 0.0
                        if kind == "phase_discontinuity":
                            details = (
                                f"Phase discontinuity on ch{ch} at {ts:.4f}s: "
                                f"|d2|={spike_val:.4f} (z={z_val:.1f}, AR-err={ar_ratio:.1f}x)"
                            )
                        else:
                            details = (
                                f"Click/impulse on ch{ch} at {ts:.4f}s: "
                                f"|d2|={spike_val:.4f} ({spike_db:.1f} dBFS, z={z_val:.1f})"
                            )

                    counts[kind] += 1
                    sev = "critical" if (spike_val > 0.08 or kind in ("phase_discontinuity", "inter_track_click")) else "warn"
                    anomalies.append(
                        Anomaly(
                            kind=kind,
                            severity=sev,
                            timestamp_s=round(ts, 5),
                            level_db=round(spike_db, 2),
                            channel=ch,
                            details=details,
                        )
                    )

        # ------------------------------------------------------------------
        # 2. DC offset jump detector (4 Hz Butterworth LPF + plateau median/MAD)
        #    Suppresses sub-bass (33 / 46.88 Hz) by > 85 dB to eliminate false
        #    dc_jump hits on live music tracks while catching real DC steps.
        # ------------------------------------------------------------------
        if n_samples >= max(64, int(round(sr * 0.25))):
            dec_factor = max(1, int(sr // 2400.0))
            n_dec = n_samples // dec_factor
            if dec_factor > 1:
                x_dec = np.mean(x[: n_dec * dec_factor].reshape(n_dec, dec_factor), axis=1)
                sr_dec = sr / float(dec_factor)
            else:
                x_dec = x
                sr_dec = sr

            if x_dec.shape[0] > 32 and sr_dec > 20.0:
                sos = butter(4, 4.0, btype="low", fs=sr_dec, output="sos")
                # Pad with 50 ms local mean (NOT single-sample x_dec[0]!) so a non-zero
                # instantaneous sine phase at t=0 never causes 4 Hz LPF startup ringing.
                edge_mean_n = min(x_dec.shape[0] // 4, max(8, int(round(0.050 * sr_dec))))
                pad_n = max(32, int(round(0.250 * sr_dec)))
                left_dc = float(np.mean(x_dec[:edge_mean_n]))
                right_dc = float(np.mean(x_dec[-edge_mean_n:]))
                padded_dec = np.concatenate(
                    [np.full(pad_n, left_dc), x_dec, np.full(pad_n, right_dc)]
                )
                dc_trace = sosfiltfilt(sos, padded_dec, padtype=None)[pad_n : pad_n + x_dec.shape[0]]
            else:
                dc_trace = x_dec

            dur_dec = dc_trace.shape[0] / sr_dec
            plat_far = min(0.250, dur_dec * 0.25)
            plat_near = min(0.025, plat_far * 0.2)
            far_n = max(4, int(round(plat_far * sr_dec)))
            near_n = max(1, int(round(plat_near * sr_dec)))
            step_n = max(1, int(round(0.020 * sr_dec)))

            dc_candidates: list[tuple[float, float]] = []
            for center in range(far_n, dc_trace.shape[0] - far_n, step_n):
                left = dc_trace[center - far_n : center - near_n]
                right = dc_trace[center + near_n : center + far_n]
                if left.size < 4 or right.size < 4:
                    continue
                med_l = float(np.median(left))
                med_r = float(np.median(right))
                delta = abs(med_r - med_l)
                if delta < dc_jump_threshold:
                    continue
                mad_l = 1.4826 * float(np.median(np.abs(left - med_l)))
                mad_r = 1.4826 * float(np.median(np.abs(right - med_r)))
                if max(mad_l, mad_r) < 0.35 * delta:
                    dc_candidates.append((center / sr_dec + time_offset_s, delta))

            # Merge nearby candidate centers within 0.45 s, retaining peak step magnitude
            if dc_candidates:
                clusters_dc: list[list[tuple[float, float]]] = [[dc_candidates[0]]]
                for item in dc_candidates[1:]:
                    if item[0] - clusters_dc[-1][-1][0] <= 0.45:
                        clusters_dc[-1].append(item)
                    else:
                        clusters_dc.append([item])
                for cl in clusters_dc:
                    ts, step_val = max(cl, key=lambda pair: pair[1])
                    step_db = linear_to_db(step_val)
                    near_b = _near_boundary(ts)
                    counts["dc_jump"] += 1
                    anomalies.append(
                        Anomaly(
                            kind="dc_jump",
                            severity="critical" if step_val >= 0.05 else "warn",
                            timestamp_s=round(ts, 4),
                            level_db=round(step_db, 2),
                            channel=ch,
                            details=(
                                f"DC offset plateau jump on ch{ch} at {ts:.4f}s: "
                                f"delta={step_val:.4f} ({step_db:.1f} dBFS)"
                                + (f" near boundary {near_b:.3f}s" if near_b is not None else "")
                            ),
                        )
                    )

        # ------------------------------------------------------------------
        # 3. Mid-stream mute / dropout detector (10 ms RMS frames)
        # ------------------------------------------------------------------
        mute_frame = max(16, int(round(sr * 0.010)))  # 10 ms
        if n_samples >= mute_frame * 4:
            n_mframes = n_samples // mute_frame
            m_blocks = x[: n_mframes * mute_frame].reshape(n_mframes, mute_frame)
            m_rms = np.sqrt(np.mean(m_blocks * m_blocks, axis=1))
            m_rms_db = 20.0 * np.log10(np.maximum(m_rms, 1e-12))

            is_silent = m_rms_db < mute_threshold_dbfs
            is_active = m_rms_db >= (mute_threshold_dbfs + 15.0)
            active_indices = np.flatnonzero(is_active)

            if active_indices.size >= 2:
                first_active = int(active_indices[0])
                last_active = int(active_indices[-1])
                min_frames = max(1, int(np.ceil(mute_min_ms / 10.0)))

                i = first_active
                while i < last_active:
                    if is_silent[i]:
                        j = i
                        while j < last_active and is_silent[j]:
                            j += 1
                        run_len = j - i
                        run_s = (run_len * mute_frame) / sr
                        ts_start = (i * mute_frame) / sr + time_offset_s
                        ts_mid = ((i + j) * 0.5 * mute_frame) / sr + time_offset_s
                        # Ignore intentional inter-track gaps longer than max_dropout_s or at track boundaries
                        if run_len >= min_frames and run_s <= max_dropout_s and _near_boundary(ts_mid) is None:
                            counts["mute_dropout"] += 1
                            anomalies.append(
                                Anomaly(
                                    kind="mute_dropout",
                                    severity="critical" if run_s >= 0.03 else "warn",
                                    timestamp_s=round(ts_start, 4),
                                    level_db=round(float(np.min(m_rms_db[i:j])), 2),
                                    channel=ch,
                                    details=(
                                        f"Audio dropout/mute on ch{ch} at {ts_start:.4f}s "
                                        f"for {run_s * 1000.0:.1f} ms (< {mute_threshold_dbfs:.1f} dBFS)"
                                    ),
                                )
                            )
                        i = j
                    else:
                        i += 1

        # ------------------------------------------------------------------
        # 4. Hard digital clipping runs (>=3 consecutive full-scale or >1.0001 float)
        # ------------------------------------------------------------------
        col_abs = np.abs(x)
        clip_mask = col_abs > 1.0001
        flat_mask = col_abs >= 0.999969
        if np.any(flat_mask):
            pad_f = np.concatenate(([False], flat_mask, [False]))
            edges_f = np.diff(pad_f.astype(np.int8))
            for s_idx, e_idx in zip(
                np.flatnonzero(edges_f == 1),
                np.flatnonzero(edges_f == -1),
                strict=True,
            ):
                if (e_idx - s_idx) >= 3:
                    clip_mask[s_idx:e_idx] = True
        if np.any(clip_mask):
            total_clipped_samples += int(np.count_nonzero(clip_mask))
            pad_c = np.concatenate(([False], clip_mask, [False]))
            edges_c = np.diff(pad_c.astype(np.int8))
            c_starts = np.flatnonzero(edges_c == 1)
            c_ends = np.flatnonzero(edges_c == -1)
            last_clip_s = -10.0
            for s_idx, e_idx in zip(c_starts, c_ends, strict=True):
                ts = float(s_idx) / sr + time_offset_s
                if ts - last_clip_s < cooldown_ms / 1000.0:
                    continue
                last_clip_s = ts
                run_n = int(e_idx - s_idx)
                pk_db = linear_to_db(float(np.max(col_abs[s_idx:e_idx])))
                counts["clip"] += 1
                anomalies.append(
                    Anomaly(
                        kind="clip",
                        severity="critical",
                        timestamp_s=round(ts, 5),
                        level_db=round(pk_db, 2),
                        channel=ch,
                        details=(
                            f"Hard digital clipping on ch{ch} at {ts:.4f}s "
                            f"({run_n} samples, peak={pk_db:+.2f} dBFS)"
                        ),
                    )
                )

    # Rank anomalies by severity and timestamp, keep top_n
    sev_rank = {"critical": 0, "warn": 1, "info": 2}
    anomalies.sort(key=lambda a: (sev_rank.get(a.severity, 3), a.timestamp_s or 0.0))
    total_glitches = sum(counts.values())

    eff_encoding = (
        "dop"
        if (dop_audit and dop_audit.get("is_dop"))
        else (detected_encoding if not is_dsd or detected_encoding != "pcm" else "dsd_1bit")
    )
    return {
        "metrics": {
            "duration_s": round(duration_s, 4),
            "channels": n_channels,
            "detected_encoding": eff_encoding,
            "demodulated_for_glitch_scan": demodulated_for_glitch_scan,
            "demodulated_sample_rate": demod_sr,
            "dop_container_audit": dop_audit if (dop_audit and dop_audit.get("is_dop")) else None,
            "total_glitches": total_glitches,
            "glitch_free": total_glitches == 0,
            "clipped_samples": total_clipped_samples,
            "max_abs_d1": round(max_abs_d1, 6),
            "max_abs_d2": round(max_abs_d2, 6),
            "counts": counts,
            "hardware_microglitch_summary": {
                "clicks_and_impulses": counts["click"] + counts["inter_track_click"],
                "phase_discontinuities": counts["phase_discontinuity"],
                "dc_plateau_jumps": counts["dc_jump"],
                "mute_dropouts": counts["mute_dropout"],
                "hard_clip_events": counts["clip"],
                "dop_marker_discontinuities": counts["dop_marker_discontinuity"],
                "dop_zero_word_corruptions": counts["dop_zero_word_corruption"],
                "dop_silence_pattern_dropouts": counts["dop_silence_pattern_dropout"],
            },
        },
        "anomalies": anomalies[:top_n],
    }
