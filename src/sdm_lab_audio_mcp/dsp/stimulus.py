"""Reference audio test stimulus synthesizer (`generate_reference_stimulus`).

Generates calibrated WAV files (Float64 / Float32 / PCM24 / PCM32 / PCM16, 44.1-768 kHz):
- `inter_sample_peak`: +3.01..+4.5 dBTP inter-sample over stimulus (samples <= 0.0 dBFS)
- `clipped_master`: controlled DR hard-clipped master with 3..25-sample plateaus + 6.5-7.5 kHz sibilance burst
- `dynamic_program_step`: stepped -45 -> -10 -> -45 -> -70 dBFS envelope for DRC / gate validation
- `bandlimited_white_noise`: 20 Hz - 20 kHz noise with >220 dB brickwall stopband above 22.05 kHz
- `dirac_impulse`: exact unit impulse for FIR/oversampler impulse-response & pre-ringing tests
- `multitone_32`: APx-style 32-tone log multitone (20 Hz - 20 kHz, Schroeder phases)
- Plus standard `sine`, `997hz`, `ccif`, `smpte`, `log_sweep` presets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from sdm_lab_audio_mcp.audio.generator import (
    generate_997hz,
    generate_ccif_imd,
    generate_log_sweep,
    generate_sine,
    generate_smpte_imd,
)
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d, linear_to_db

SUBTYPE_MAP: dict[str, str] = {
    "float64": "DOUBLE",
    "f64": "DOUBLE",
    "double": "DOUBLE",
    "float32": "FLOAT",
    "f32": "FLOAT",
    "float": "FLOAT",
    "pcm32": "PCM_32",
    "s32": "PCM_32",
    "s32_le": "PCM_32",
    "int32": "PCM_32",
    "pcm24": "PCM_24",
    "s24": "PCM_24",
    "s24_le": "PCM_24",
    "int24": "PCM_24",
    "pcm16": "PCM_16",
    "s16": "PCM_16",
    "s16_le": "PCM_16",
    "int16": "PCM_16",
}


def _measure_true_peak_16x_fast(signal: np.ndarray) -> float:
    """Measure 16x Sinc-interpolated True Peak (dBTP) on up to first 2 seconds for quick reporting."""
    arr = ensure_2d(signal)
    n_check = min(arr.shape[0], 192000)
    sub = arr[:n_check]
    up = resample_poly(sub, 16, 1, axis=0, window=("kaiser", 12.0))
    return float(linear_to_db(float(np.max(np.abs(up)))))


def generate_inter_sample_peak(
    duration_s: float = 2.0,
    sample_rate: int = 48000,
    target_dbtp: float = 3.5,
    channels: int = 2,
    sample_peak_ceiling: float = 0.999,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize an Inter-Sample Peak (+3.01 .. +4.5+ dBTP) stimulus with all discrete samples <= 0 dBFS."""
    n = max(64, int(round(duration_s * sample_rate)))
    idx = np.arange(n, dtype=np.float64)

    # Pure Fs/4 cosine shifted by 45 degrees -> discrete ±sqrt(2)/2 scaled to ceiling = +3.01 dBTP
    cos_fs4 = np.cos(0.5 * np.pi * idx + 0.25 * np.pi)
    cos_fs4 = cos_fs4 / float(np.max(np.abs(cos_fs4))) * sample_peak_ceiling

    if target_dbtp <= 3.05:
        gain = min(1.0, 10.0 ** ((target_dbtp - 3.0103) / 20.0))
        mono = cos_fs4 * gain
        mode_desc = "fs_div_4_phase_45deg"
    else:
        # Alternating Gibbs pattern with periodic phase-flip doublets [+1, +1] / [-1, -1]:
        # every discrete sample has |x| == sample_peak_ceiling (<= 0 dBFS), while Sinc peak hits +3.5..+5.5 dBTP.
        # Vary lobe length `half_period` to match target_dbtp closely!
        if target_dbtp <= 3.6:
            half_period = 4
        elif target_dbtp <= 4.1:
            half_period = 6
        else:
            half_period = 10
        period = 2 * half_period
        block = np.empty(period, dtype=np.float64)
        for k in range(half_period):
            # Alternating signs ending on +1 at k=half_period-1
            sign = 1.0 if ((half_period - 1 - k) % 2 == 0) else -1.0
            block[k] = sign
        for k in range(half_period):
            # Mirror symmetrically so [half_period-1, half_period] is (+1, +1) doublet!
            sign = 1.0 if (k % 2 == 0) else -1.0
            block[half_period + k] = sign

        reps = int(np.ceil(n / float(period)))
        gibbs = np.tile(block, reps)[:n] * sample_peak_ceiling

        # Calibrate blend/scale so peak stays <= sample_peak_ceiling and true peak approaches target_dbtp
        tp_gibbs = _measure_true_peak_16x_fast(gibbs[: min(n, 4096)])
        if tp_gibbs > target_dbtp:
            scale = 10.0 ** ((target_dbtp - tp_gibbs) / 20.0)
            mono = gibbs * min(1.0, scale)
        else:
            mono = gibbs
        mode_desc = f"gibbs_doublet_L{half_period}"

    # Smooth 2 ms fade-in/out on ends to avoid file-edge clicks
    fade_n = min(n // 10, max(8, int(round(sample_rate * 0.002))))
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / float(fade_n)))
        mono[:fade_n] *= ramp
        mono[-fade_n:] *= ramp[::-1]

    sig = np.tile(mono[:, np.newaxis], (1, channels))
    tp_meas = _measure_true_peak_16x_fast(sig)
    return sig, {
        "preset": "inter_sample_peak",
        "pattern": mode_desc,
        "target_dbtp": round(float(target_dbtp), 2),
        "measured_true_peak_16x_dbtp": round(tp_meas, 2),
        "sample_peak_dbfs": round(linear_to_db(float(np.max(np.abs(sig)))), 3),
    }


def generate_clipped_master(
    duration_s: float = 3.0,
    sample_rate: int = 48000,
    drive_db: float = 12.0,
    clip_ceiling: float = 0.999,
    include_sibilance_burst: bool = True,
    channels: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize a brickwall-clipped 'loudness war' master with 3..25-sample flat plateaus + 6.5-7.5 kHz sibilance."""
    n = max(128, int(round(duration_s * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Rich musical harmonic complex (bass 65/130 Hz + chords 261/392/523 Hz + upper 1100/2400 Hz)
    base = (
        0.42 * np.sin(2.0 * np.pi * 65.4 * t)
        + 0.25 * np.sin(2.0 * np.pi * 130.8 * t + 0.3)
        + 0.18 * np.sin(2.0 * np.pi * 261.6 * t + 0.7)
        + 0.15 * np.sin(2.0 * np.pi * 392.0 * t + 1.1)
        + 0.12 * np.sin(2.0 * np.pi * 523.25 * t + 1.9)
        + 0.08 * np.sin(2.0 * np.pi * 1100.0 * t + 0.4)
        + 0.05 * np.sin(2.0 * np.pi * 2400.0 * t + 2.1)
    )
    # Slow dynamic envelope so some passages clip into 3..25 sample flat shelves
    env = 0.75 + 0.25 * np.sin(2.0 * np.pi * 1.5 * t)
    driven = (base / max(float(np.max(np.abs(base))), 1e-9)) * env * (10.0 ** (drive_db / 20.0))
    clipped = np.clip(driven, -clip_ceiling, clip_ceiling)

    # Optional vocal sibilance bursts (6.5 - 7.5 kHz bandpassed noise/tones) for De-Esser testing
    sibilance_windows_s: list[list[float]] = []
    if include_sibilance_burst and sample_rate >= 22050:
        rng = np.random.default_rng(seed)
        # Place 2 short 180 ms sibilant bursts (at 30% and 70% of duration)
        for frac in (0.30, 0.70):
            t0 = duration_s * frac
            t1 = min(duration_s - 0.05, t0 + 0.18)
            i0 = int(round(t0 * sample_rate))
            i1 = int(round(t1 * sample_rate))
            if i1 - i0 > 64:
                nb = i1 - i0
                tb = np.arange(nb, dtype=np.float64) / float(sample_rate)
                # Multi-carrier sibilance energy strictly in 6.5 - 7.5 kHz
                sib = np.zeros(nb, dtype=np.float64)
                for f_s in np.linspace(6500.0, 7500.0, 11):
                    sib += np.sin(2.0 * np.pi * f_s * tb + rng.uniform(0, 2 * np.pi))
                sib /= max(float(np.max(np.abs(sib))), 1e-9)
                win_b = np.sin(np.pi * np.arange(nb) / float(nb)) ** 2
                clipped[i0:i1] = np.clip(clipped[i0:i1] * 0.65 + 0.45 * sib * win_b, -clip_ceiling, clip_ceiling)
                sibilance_windows_s.append([round(t0, 3), round(t1, 3)])

    # Count clipped plateaus
    flat_mask = np.abs(clipped) >= (clip_ceiling - 1e-5)
    pad = np.concatenate(([False], flat_mask, [False]))
    edges = np.diff(pad.astype(np.int8))
    run_lens = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    plateaus_3plus = int(np.count_nonzero(run_lens >= 3))
    max_plateau = int(np.max(run_lens)) if run_lens.size > 0 else 0

    rms = float(np.sqrt(np.mean(clipped * clipped)))
    peak = float(np.max(np.abs(clipped)))
    crest_db = linear_to_db(peak / max(rms, 1e-12))

    sig = np.tile(clipped[:, np.newaxis], (1, channels))
    return sig, {
        "preset": "clipped_master",
        "drive_db": round(float(drive_db), 2),
        "crest_factor_db": round(crest_db, 2),
        "rms_dbfs": round(linear_to_db(rms), 2),
        "peak_dbfs": round(linear_to_db(peak), 3),
        "clipped_plateaus_3plus": plateaus_3plus,
        "max_plateau_samples": max_plateau,
        "sibilance_windows_s": sibilance_windows_s,
    }


def generate_dynamic_program_step(
    duration_s: float = 4.0,
    sample_rate: int = 48000,
    levels_dbfs: tuple[float, ...] = (-45.0, -10.0, -45.0, -70.0),
    channels: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize a stepped dynamic envelope (-45 -> -10 -> -45 -> -70 dBFS) for Late-Night DRC / gate verification."""
    n = max(256, int(round(duration_s * sample_rate)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Broadband harmonic program carrier (normalized to 0 dBFS RMS = 1.0 -> scaled by target RMS dBFS)
    carrier = (
        0.55 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 997.0 * t + 0.5)
        + 0.25 * np.sin(2.0 * np.pi * 3150.0 * t + 1.2)
    )
    carrier = carrier / max(float(np.sqrt(np.mean(carrier * carrier))), 1e-12)

    n_steps = len(levels_dbfs)
    step_n = n // n_steps
    env = np.empty(n, dtype=np.float64)
    step_schedule: list[dict[str, float]] = []
    ramp_n = min(step_n // 8, max(4, int(round(sample_rate * 0.002))))

    for i, lvl_db in enumerate(levels_dbfs):
        s0 = i * step_n
        s1 = n if i == n_steps - 1 else (i + 1) * step_n
        amp = 10.0 ** (float(lvl_db) / 20.0)
        env[s0:s1] = amp
        if i > 0 and ramp_n > 1:
            prev_amp = 10.0 ** (float(levels_dbfs[i - 1]) / 20.0)
            w = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_n) / float(ramp_n)))
            env[s0 : s0 + ramp_n] = prev_amp * (1.0 - w) + amp * w
        step_schedule.append(
            {
                "step_index": i,
                "t_start_s": round(s0 / float(sample_rate), 4),
                "t_end_s": round(s1 / float(sample_rate), 4),
                "target_rms_dbfs": round(float(lvl_db), 2),
            }
        )

    mono = np.clip(carrier * env, -0.9999, 0.9999)
    sig = np.tile(mono[:, np.newaxis], (1, channels))
    return sig, {
        "preset": "dynamic_program_step",
        "levels_dbfs": [float(v) for v in levels_dbfs],
        "step_schedule": step_schedule,
    }


def generate_bandlimited_white_noise(
    duration_s: float = 2.0,
    sample_rate: int = 48000,
    f_low_hz: float = 20.0,
    f_high_hz: float = 20000.0,
    stopband_hz: float = 22050.0,
    amplitude_dbfs: float = -12.0,
    channels: int = 2,
    seed: int = 12345,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate deterministic white noise strictly bandlimited to [f_low_hz, f_high_hz] with <-220 dB above stopband_hz."""
    n = max(256, int(round(duration_s * sample_rate)))
    rng = np.random.default_rng(seed)
    nyq = sample_rate * 0.5
    eff_hi = min(float(f_high_hz), nyq * 0.92)
    eff_stop = min(max(float(stopband_hz), eff_hi + 200.0), nyq * 0.98)

    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    # Exact brickwall spectral mask with smooth raised-cosine transition [eff_hi, eff_stop]
    mask = np.zeros_like(freqs, dtype=np.float64)
    in_pass = (freqs >= f_low_hz) & (freqs <= eff_hi)
    mask[in_pass] = 1.0
    in_trans = (freqs > eff_hi) & (freqs < eff_stop)
    if np.any(in_trans):
        u = (freqs[in_trans] - eff_hi) / max(eff_stop - eff_hi, 1e-6)
        mask[in_trans] = 0.5 * (1.0 + np.cos(np.pi * u))

    cols: list[np.ndarray] = []
    target_rms = 10.0 ** (amplitude_dbfs / 20.0)
    for _ in range(channels):
        raw = rng.standard_normal(n)
        spec = np.fft.rfft(raw) * mask
        x = np.fft.irfft(spec, n=n)
        cur_rms = float(np.sqrt(np.mean(x * x)))
        if cur_rms > 0:
            x = x * (target_rms / cur_rms)
        pk = float(np.max(np.abs(x)))
        if pk > 0.999:
            x = x * (0.999 / pk)
        cols.append(x)

    sig = np.column_stack(cols)
    return sig, {
        "preset": "bandlimited_white_noise",
        "f_low_hz": round(float(f_low_hz), 1),
        "f_high_hz": round(eff_hi, 1),
        "stopband_hz": round(eff_stop, 1),
        "rms_dbfs": round(linear_to_db(float(np.sqrt(np.mean(sig * sig)))), 2),
        "peak_dbfs": round(linear_to_db(float(np.max(np.abs(sig)))), 2),
    }


def generate_dirac_impulse(
    duration_s: float = 1.0,
    sample_rate: int = 48000,
    amplitude_dbfs: float = 0.0,
    impulse_position_ratio: float = 0.25,
    channels: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate an exact unit Dirac impulse at sample index `round(N * impulse_position_ratio)`."""
    n = max(64, int(round(duration_s * sample_rate)))
    pos = int(np.clip(round(n * impulse_position_ratio), 16, n - 17))
    amp = min(1.0, 10.0 ** (amplitude_dbfs / 20.0))
    sig = np.zeros((n, channels), dtype=np.float64)
    sig[pos, :] = amp
    return sig, {
        "preset": "dirac_impulse",
        "impulse_sample_index": pos,
        "impulse_timestamp_s": round(pos / float(sample_rate), 6),
        "amplitude_dbfs": round(linear_to_db(amp), 3),
    }


def generate_multitone_32(
    duration_s: float = 2.0,
    sample_rate: int = 48000,
    f_low_hz: float = 20.0,
    f_high_hz: float = 20000.0,
    n_tones: int = 32,
    amplitude_dbfs: float = -1.0,
    channels: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate an APx-style 32-tone logarithmic multitone (Schroeder phases, FFT-bin coherent)."""
    n = max(1024, int(round(duration_s * sample_rate)))
    df = float(sample_rate) / float(n)
    nyq = sample_rate * 0.5
    eff_hi = min(float(f_high_hz), nyq * 0.94)
    eff_lo = max(float(f_low_hz), df * 3.0)

    raw_freqs = np.geomspace(eff_lo, eff_hi, max(2, int(n_tones)))
    # Snap each tone to a unique odd FFT bin to minimize spectral leakage & harmonic overlap
    used_bins: set[int] = set()
    tone_freqs: list[float] = []
    for f in raw_freqs:
        b = max(3, int(round(f / df)))
        if b % 2 == 0:
            b += 1
        while b in used_bins:
            b += 2
        if b * df >= nyq * 0.98:
            break
        used_bins.add(b)
        tone_freqs.append(b * df)

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    mono = np.zeros(n, dtype=np.float64)
    m_tones = len(tone_freqs)
    # Schroeder phases minimize crest factor (~10-12 dB)
    for k, fk in enumerate(tone_freqs):
        phi = np.pi * k * (k + 1) / float(max(m_tones, 1))
        mono += np.cos(2.0 * np.pi * fk * t + phi)

    target_pk = 10.0 ** (amplitude_dbfs / 20.0)
    pk = float(np.max(np.abs(mono)))
    if pk > 0:
        mono = mono * (target_pk / pk)
    rms = float(np.sqrt(np.mean(mono * mono)))
    crest_db = linear_to_db(float(np.max(np.abs(mono))) / max(rms, 1e-12))
    sig = np.tile(mono[:, np.newaxis], (1, channels))
    return sig, {
        "preset": "multitone_32",
        "tone_count": m_tones,
        "tone_freqs_hz": [round(f, 2) for f in tone_freqs],
        "peak_dbfs": round(linear_to_db(float(np.max(np.abs(sig)))), 2),
        "rms_dbfs": round(linear_to_db(rms), 2),
        "crest_factor_db": round(crest_db, 2),
    }


def synthesize_and_write_stimulus(
    preset: str,
    output_wav_path: Path,
    sample_rate: int = 48000,
    duration_s: float = 2.0,
    channels: int = 2,
    bit_format: str = "float64",
    amplitude_dbfs: float = -1.0,
    freq_hz: float = 997.0,
    f_start_hz: float = 20.0,
    f_end_hz: float | None = None,
    target_dbtp: float = 3.5,
    drive_db: float = 12.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize a named reference stimulus and write it as a calibrated WAV file."""
    fmt_key = bit_format.lower().strip()
    if fmt_key not in SUBTYPE_MAP:
        raise ValueError(
            f"Unsupported bit_format '{bit_format}'. Use one of: float64, float32, pcm32, pcm24, pcm16."
        )
    subtype = SUBTYPE_MAP[fmt_key]
    p_key = preset.lower().strip()

    if p_key == "inter_sample_peak":
        sig, meta = generate_inter_sample_peak(
            duration_s=duration_s,
            sample_rate=sample_rate,
            target_dbtp=target_dbtp,
            channels=channels,
        )
    elif p_key == "clipped_master":
        sig, meta = generate_clipped_master(
            duration_s=duration_s,
            sample_rate=sample_rate,
            drive_db=drive_db,
            channels=channels,
            seed=seed,
        )
    elif p_key == "dynamic_program_step":
        sig, meta = generate_dynamic_program_step(
            duration_s=duration_s,
            sample_rate=sample_rate,
            channels=channels,
        )
    elif p_key == "bandlimited_white_noise":
        sig, meta = generate_bandlimited_white_noise(
            duration_s=duration_s,
            sample_rate=sample_rate,
            f_low_hz=f_start_hz,
            f_high_hz=f_end_hz if f_end_hz is not None else 20000.0,
            amplitude_dbfs=amplitude_dbfs,
            channels=channels,
            seed=seed,
        )
    elif p_key == "dirac_impulse":
        sig, meta = generate_dirac_impulse(
            duration_s=duration_s,
            sample_rate=sample_rate,
            amplitude_dbfs=amplitude_dbfs,
            channels=channels,
        )
    elif p_key == "multitone_32":
        sig, meta = generate_multitone_32(
            duration_s=duration_s,
            sample_rate=sample_rate,
            f_low_hz=f_start_hz,
            f_high_hz=f_end_hz if f_end_hz is not None else 20000.0,
            amplitude_dbfs=amplitude_dbfs,
            channels=channels,
        )
    elif p_key == "997hz":
        sig = generate_997hz(duration_s, sample_rate, amplitude_dbfs, channels)
        meta = {"preset": "997hz", "freq_hz": 997.0, "amplitude_dbfs": amplitude_dbfs}
    elif p_key == "sine":
        sig = generate_sine(freq_hz, duration_s, sample_rate, amplitude_dbfs, channels)
        meta = {"preset": "sine", "freq_hz": freq_hz, "amplitude_dbfs": amplitude_dbfs}
    elif p_key == "ccif":
        sig = generate_ccif_imd(duration_s, sample_rate, amplitude_dbfs=amplitude_dbfs, channels=channels)
        meta = {"preset": "ccif", "f1_hz": 19000.0, "f2_hz": 20000.0, "amplitude_dbfs": amplitude_dbfs}
    elif p_key == "smpte":
        sig = generate_smpte_imd(duration_s, sample_rate, amplitude_dbfs=amplitude_dbfs, channels=channels)
        meta = {"preset": "smpte", "f1_hz": 60.0, "f2_hz": 7000.0, "amplitude_dbfs": amplitude_dbfs}
    elif p_key == "log_sweep":
        eff_end = f_end_hz if f_end_hz is not None else min(sample_rate * 0.47, 90000.0)
        sig = generate_log_sweep(
            duration_s,
            sample_rate,
            f_start_hz=f_start_hz,
            f_end_hz=eff_end,
            amplitude_dbfs=amplitude_dbfs,
            channels=channels,
        )
        meta = {"preset": "log_sweep", "f_start_hz": f_start_hz, "f_end_hz": eff_end, "amplitude_dbfs": amplitude_dbfs}
    else:
        raise ValueError(
            f"Unsupported stimulus preset '{preset}'. Choose from: inter_sample_peak, clipped_master, "
            "dynamic_program_step, bandlimited_white_noise, dirac_impulse, multitone_32, "
            "sine, 997hz, ccif, smpte, log_sweep."
        )

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_to_write = sig if subtype == "DOUBLE" else (sig.astype(np.float32) if subtype == "FLOAT" else np.clip(sig, -1.0, 1.0 - 1e-12))
    sf.write(str(out_path), data_to_write, int(sample_rate), subtype=subtype)

    return {
        **meta,
        "wav_path": str(out_path),
        "sample_rate": int(sample_rate),
        "channels": int(sig.shape[1]),
        "frames": int(sig.shape[0]),
        "duration_s": round(sig.shape[0] / float(sample_rate), 4),
        "bit_format": fmt_key,
        "wav_subtype": subtype,
    }
