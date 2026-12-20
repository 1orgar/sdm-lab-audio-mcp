"""Synthetic live Music.app track monitoring tests (segmentation, ISP True Peak, transitions)."""

from __future__ import annotations

import numpy as np

from sdm_lab_audio_mcp.dsp.track_monitor import (
    analyze_track_session,
    compute_true_peak_dbtp,
)
from sdm_lab_audio_mcp.models import CoreAudioEvent


def _make_music_like_segment(
    duration_s: float,
    sample_rate: int,
    base_freq: float = 110.0,
    rms_target_dbfs: float = -14.0,
    seed: int = 1,
) -> np.ndarray:
    """Create a dynamic harmonic + pink-ish music-like stereo segment with natural roll-off."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(seed)

    mono = np.zeros(n, dtype=np.float64)
    # Harmonic stack with natural 1/f spectral tilt
    for k in range(1, 18):
        f = base_freq * k
        if f >= sample_rate * 0.42:
            break
        amp = 1.0 / (k**1.15)
        phase = rng.uniform(0, 2 * np.pi)
        mono += amp * np.sin(2.0 * np.pi * f * t + phase)

    # Gentle dynamic envelope (mimics musical phrasing)
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 1.5 * t)
    mono *= env

    # Normalize to target RMS
    cur_rms = float(np.sqrt(np.mean(mono**2)))
    target_rms = 10.0 ** (rms_target_dbfs / 20.0)
    if cur_rms > 0:
        mono *= target_rms / cur_rms

    # Smooth 15 ms fade-in/out to avoid synthetic edge clicks
    fade_n = min(n // 4, int(round(sample_rate * 0.015)))
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
        mono[:fade_n] *= ramp
        mono[-fade_n:] *= ramp[::-1]

    return np.column_stack([mono, mono * 0.98])


def test_true_peak_detects_inter_sample_overs() -> None:
    """A 0 dBFS fs/4 sine sampled at 45 deg has sample peaks ~0.707 (-3 dBFS) but True Peak ~0 dBTP;
    scaling by 1.35 keeps sample peaks < 0.96 (-0.35 dBFS) while True Peak exceeds +2.6 dBTP!"""
    n = 4800
    idx = np.arange(n, dtype=np.float64)
    # Exact fs/4 sine sampled at pi/4, 3pi/4, 5pi/4, 7pi/4 -> all samples = +/- 0.7071 * gain
    gain = 1.35
    x = gain * np.sin(0.5 * np.pi * idx + 0.25 * np.pi)
    assert float(np.max(np.abs(x))) < 0.97  # No sample-level clipping!

    tp_dbtp, isp_count = compute_true_peak_dbtp(x, oversample=4)
    assert tp_dbtp > 2.0  # True peak catches the inter-sample over (~ +2.6 dBTP)
    assert isp_count > 100


def test_live_track_session_segmentation_and_transition_glitches() -> None:
    """Simulate Music.app session: silence -> Track 1 -> pause -> Track 2 (with click & SR switch) -> silence."""
    sr = 96000
    lead_sil = np.zeros((int(0.5 * sr), 2), dtype=np.float64)
    track1 = _make_music_like_segment(1.5, sr, base_freq=130.8, rms_target_dbfs=-14.0, seed=10)
    gap = np.zeros((int(0.6 * sr), 2), dtype=np.float64)
    track2 = _make_music_like_segment(1.8, sr, base_freq=196.0, rms_target_dbfs=-12.0, seed=20)
    tail_sil = np.zeros((int(0.4 * sr), 2), dtype=np.float64)

    # Inject an inter-track click right at the start of Track 2 (t ~ 2.60 s)
    track2[int(0.03 * sr), 0] += 0.45

    session_audio = np.vstack([lead_sil, track1, gap, track2, tail_sil])

    events = [
        CoreAudioEvent(
            timestamp_s=2.55,
            event_type="sample_rate_changed",
            old_value=44100.0,
            new_value=48000.0,
            details="Switched 44.1k -> 48k between tracks",
        ),
        CoreAudioEvent(
            timestamp_s=2.58,
            event_type="track_changed",
            old_value="Artist A - Track 1",
            new_value="Artist B - Track 2",
            details="Track changed in Music.app",
        ),
    ]

    res = analyze_track_session(session_audio, sample_rate=sr, events=events)
    m = res["metrics"]
    anoms = res["anomalies"]

    # Should identify 2 active track segments and 3 silence segments (lead, gap, tail)
    assert m["active_segment_count"] == 2
    assert m["silence_segment_count"] >= 3
    assert 0.20 < m["silence_ratio"] < 0.45
    assert m["crest_factor_db"] > 4.0
    assert m["spectral_tilt_db_per_dec"] is not None
    assert m["spectral_tilt_db_per_dec"] < 0.0  # musical downward tilt
    assert m["sr_switch_count"] == 1

    # Click at t=2.63s is within 0.25s of the track/SR boundary -> flagged as inter_track_click!
    assert m["glitch_counts"]["inter_track_click"] >= 1
    assert any(a.kind == "inter_track_click" for a in anoms)
    assert any(a.kind == "sr_switch" for a in anoms)

    # Active segments should include track label for Track 2 and mark boundary_click_detected
    active_segs = [s for s in m["segments"] if not s["is_silence"]]
    assert len(active_segs) == 2
    assert active_segs[1]["track_label"] == "Artist B - Track 2"
    assert active_segs[1]["boundary_click_detected"] is True


def test_live_track_session_gapless_split_on_event() -> None:
    """Gapless playback (no silence between tracks) still splits segments using CoreAudio track_changed events."""
    sr = 48000
    t1 = _make_music_like_segment(1.5, sr, base_freq=110.0, rms_target_dbfs=-15.0, seed=3)
    t2 = _make_music_like_segment(1.5, sr, base_freq=220.0, rms_target_dbfs=-10.0, seed=4)
    gapless = np.vstack([t1, t2])

    events = [
        CoreAudioEvent(
            timestamp_s=1.5,
            event_type="track_changed",
            old_value="Album - Part 1",
            new_value="Album - Part 2",
        )
    ]

    res = analyze_track_session(gapless, sample_rate=sr, events=events)
    m = res["metrics"]
    assert m["active_segment_count"] == 2
    assert m["silence_ratio"] < 0.05
    assert m["segments"][1]["track_label"] == "Album - Part 2"
