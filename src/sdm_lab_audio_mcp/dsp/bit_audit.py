"""PCM bit-activity histogram, R2R/LSB mask verifier, and Bit-Exact Identity comparator (`audit_pcm_bit_activity`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from sdm_lab_audio_mcp.models import Anomaly

CONTAINER_BIT_DEPTH: dict[str, int] = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}


def _ieee_ulp_diff_float32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 unsigned ULP distance between two float32 arrays."""
    ai = np.ascontiguousarray(a, dtype=np.float32).view(np.int32).astype(np.int64)
    bi = np.ascontiguousarray(b, dtype=np.float32).view(np.int32).astype(np.int64)
    # Map sign-magnitude IEEE ints to lexicographically ordered signed ints
    ai = np.where(ai < 0, -0x80000000 - ai, ai)
    bi = np.where(bi < 0, -0x80000000 - bi, bi)
    return np.abs(ai - bi)


def _ieee_ulp_diff_float64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 unsigned ULP distance between two float64 arrays."""
    ai = np.ascontiguousarray(a, dtype=np.float64).view(np.int64)
    bi = np.ascontiguousarray(b, dtype=np.float64).view(np.int64)
    # Ordered signed-to-unsigned uint64 conversion avoids int64 overflow on opposite signs
    au = np.where(ai < 0, (~ai).astype(np.uint64), ai.astype(np.uint64) + np.uint64(1 << 63))
    bu = np.where(bi < 0, (~bi).astype(np.uint64), bi.astype(np.uint64) + np.uint64(1 << 63))
    return np.where(au >= bu, au - bu, bu - au)


def audit_int32_bit_activity(
    int32_frames: np.ndarray,
    expected_bit_depth: int | None = None,
    container_subtype: str = "PCM_32",
) -> tuple[dict[str, Any], list[Anomaly]]:
    """Compute bit activity [0..31] (LSB=0 .. MSB/sign=31), stuck bits, & effective bit depth."""
    arr = np.asarray(int32_frames, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    n_frames, n_ch = arr.shape
    u32 = arr.view(np.uint32)

    bit_one_prob: list[float] = []
    bit_toggle_prob: list[float] = []
    stuck_zero: list[int] = []
    stuck_one: list[int] = []
    active_bits: list[int] = []

    for b in range(32):
        mask = np.uint32(1 << b)
        bits = (u32 & mask) != 0
        one_p = float(np.mean(bits)) if bits.size > 0 else 0.0
        if n_frames > 1:
            tog_p = float(np.mean(bits[1:, :] != bits[:-1, :]))
        else:
            tog_p = 0.0
        bit_one_prob.append(round(one_p, 6))
        bit_toggle_prob.append(round(tog_p, 6))
        if one_p == 0.0:
            stuck_zero.append(b)
        elif one_p == 1.0:
            stuck_one.append(b)
        else:
            active_bits.append(b)

    # Count trailing LSB zero bits [0 .. M-1] (e.g. 12 for 20-bit R2R left-justified in S32_LE)
    lsb_zero_mask_bits = 0
    for b in range(32):
        if b in stuck_zero:
            lsb_zero_mask_bits += 1
        else:
            break

    # Count leading MSB stuck bits (normal for low-level audio, or stuck rails)
    highest_active = max(active_bits) if active_bits else -1
    lowest_active = min(active_bits) if active_bits else 32
    # Effective left-justified bit depth = 32 - lsb_zero_mask_bits (e.g. [31:12] active -> 20 bits!)
    effective_bit_depth = (32 - lsb_zero_mask_bits) if active_bits else 0

    # Check interior stuck bits (strictly between lowest_active and highest_active) — real hardware/DSP fault!
    interior_stuck_zero = [b for b in stuck_zero if lowest_active < b < highest_active]
    interior_stuck_one = [b for b in stuck_one if lowest_active < b < highest_active]

    anomalies: list[Anomaly] = []
    if interior_stuck_zero or interior_stuck_one:
        anomalies.append(
            Anomaly(
                kind="stuck_pcm_bit",
                severity="critical",
                details=(
                    f"Interior stuck PCM bit(s) detected: stuck_zero={interior_stuck_zero}, "
                    f"stuck_one={interior_stuck_one} (active range [{highest_active}:{lowest_active}])"
                ),
            )
        )

    if expected_bit_depth is not None:
        exp_bd = int(expected_bit_depth)
        exp_lsb_zeros = max(0, 32 - exp_bd)
        if effective_bit_depth < exp_bd:
            anomalies.append(
                Anomaly(
                    kind="bit_depth_truncation",
                    severity="critical",
                    details=(
                        f"Effective PCM bit depth ({effective_bit_depth}-bit, lsb_zero_mask={lsb_zero_mask_bits}) "
                        f"is lower than expected {exp_bd}-bit (hidden truncation / zeroed LSBs)."
                    ),
                )
            )
        elif effective_bit_depth > exp_bd:
            anomalies.append(
                Anomaly(
                    kind="unexpected_lsb_activity",
                    severity="warn",
                    details=(
                        f"Active bits extend below expected {exp_bd}-bit boundary "
                        f"(observed {effective_bit_depth}-bit, lsb_zero_mask={lsb_zero_mask_bits}, "
                        f"expected {exp_lsb_zeros} zero LSBs — possible hidden digital volume or dither)."
                    ),
                )
            )

    metrics = {
        "frames": int(n_frames),
        "channels": int(n_ch),
        "container_subtype": container_subtype,
        "container_bits": CONTAINER_BIT_DEPTH.get(container_subtype, 32),
        "effective_bit_depth": int(effective_bit_depth),
        "lsb_zero_mask_bits": int(lsb_zero_mask_bits),
        "active_bit_count": len(active_bits),
        "active_bit_range_msb_to_lsb": [highest_active, lowest_active] if active_bits else None,
        "stuck_zero_bits": stuck_zero,
        "stuck_one_bits": stuck_one,
        "interior_stuck_bits": sorted(interior_stuck_zero + interior_stuck_one),
        "bit_toggle_probability": bit_toggle_prob,
        "bit_one_probability": bit_one_prob,
    }
    return metrics, anomalies


def audit_pcm_wav_file(
    wav_path: str | Path,
    reference_wav_path: str | Path | None = None,
    expected_bit_depth: int | None = None,
) -> dict[str, Any]:
    """Audit integer PCM bit activity of a WAV file and optionally verify Bit-Exact Identity against a reference WAV."""
    p = Path(wav_path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    info = sf.info(str(p))
    subtype = str(info.subtype)
    sr = int(info.samplerate)
    is_int_container = subtype in ("PCM_16", "PCM_24", "PCM_32", "PCM_S8", "PCM_U8")

    if is_int_container:
        raw_i32, _ = sf.read(str(p), dtype="int32", always_2d=True)
        metrics, anomalies = audit_int32_bit_activity(
            raw_i32,
            expected_bit_depth=expected_bit_depth,
            container_subtype=subtype,
        )
    else:
        # Float container: convert scaled copy to int32 for 32-bit activity view, keep native float for exact ULP diff
        raw_f64, _ = sf.read(str(p), dtype="float64", always_2d=True)
        scaled_i32 = np.clip(np.round(raw_f64 * float(2**31 - 1)), -(2**31), 2**31 - 1).astype(np.int32)
        metrics, anomalies = audit_int32_bit_activity(
            scaled_i32,
            expected_bit_depth=expected_bit_depth,
            container_subtype=subtype,
        )
        metrics["float_container_note"] = (
            f"Source file is floating-point ({subtype}); integer bit histogram computed on scaled int32 view."
        )

    metrics["sample_rate"] = sr

    # Optional Bit-Exact Identity comparison against reference_wav_path
    if reference_wav_path is not None:
        rp = Path(reference_wav_path)
        if not rp.exists():
            raise FileNotFoundError(f"Reference audio file not found: {rp}")
        r_info = sf.info(str(rp))
        r_subtype = str(r_info.subtype)
        r_is_int = r_subtype in ("PCM_16", "PCM_24", "PCM_32", "PCM_S8", "PCM_U8")

        if is_int_container and r_is_int:
            a_arr, _ = sf.read(str(p), dtype="int32", always_2d=True)
            b_arr, _ = sf.read(str(rp), dtype="int32", always_2d=True)
            n_min = min(a_arr.shape[0], b_arr.shape[0])
            c_min = min(a_arr.shape[1], b_arr.shape[1])
            same_shape = (a_arr.shape == b_arr.shape) and (int(r_info.samplerate) == sr)
            a_sub = a_arr[:n_min, :c_min].astype(np.int64)
            b_sub = b_arr[:n_min, :c_min].astype(np.int64)
            diff = np.abs(a_sub - b_sub)
            shift = 32 - max(CONTAINER_BIT_DEPTH.get(subtype, 32), CONTAINER_BIT_DEPTH.get(r_subtype, 32))
            ulp = diff >> max(0, shift)
            max_lsb_diff = int(np.max(diff)) if diff.size > 0 else 0
            max_ulp_diff = int(np.max(ulp)) if ulp.size > 0 else 0
            frame_eq = np.all(diff == 0, axis=1)
        elif subtype == "FLOAT" and r_subtype == "FLOAT":
            a_f, _ = sf.read(str(p), dtype="float32", always_2d=True)
            b_f, _ = sf.read(str(rp), dtype="float32", always_2d=True)
            n_min = min(a_f.shape[0], b_f.shape[0])
            c_min = min(a_f.shape[1], b_f.shape[1])
            same_shape = (a_f.shape == b_f.shape) and (int(r_info.samplerate) == sr)
            ulp = _ieee_ulp_diff_float32(a_f[:n_min, :c_min], b_f[:n_min, :c_min])
            max_ulp_diff = int(np.max(ulp)) if ulp.size > 0 else 0
            max_lsb_diff = max_ulp_diff
            frame_eq = np.all(ulp == 0, axis=1)
        else:
            a_d, _ = sf.read(str(p), dtype="float64", always_2d=True)
            b_d, _ = sf.read(str(rp), dtype="float64", always_2d=True)
            n_min = min(a_d.shape[0], b_d.shape[0])
            c_min = min(a_d.shape[1], b_d.shape[1])
            same_shape = (a_d.shape == b_d.shape) and (int(r_info.samplerate) == sr)
            ulp = _ieee_ulp_diff_float64(a_d[:n_min, :c_min], b_d[:n_min, :c_min])
            max_ulp_diff = int(np.max(ulp)) if ulp.size > 0 else 0
            max_lsb_diff = max_ulp_diff
            frame_eq = np.all(ulp == 0, axis=1)

        match_frames = int(np.count_nonzero(frame_eq))
        diff_frames = int(n_min - match_frames)
        match_pct = (100.0 * match_frames / float(max(n_min, 1))) if n_min > 0 else 0.0
        bad_idxs = np.flatnonzero(~frame_eq)
        first_diff = int(bad_idxs[0]) if bad_idxs.size > 0 else None
        bit_exact = bool(same_shape and diff_frames == 0 and max_ulp_diff == 0)

        metrics["bit_exact_comparison"] = {
            "reference_wav_path": str(rp),
            "reference_subtype": r_subtype,
            "reference_sample_rate": int(r_info.samplerate),
            "same_shape_and_sr": same_shape,
            "compared_frames": int(n_min),
            "bit_exact": bit_exact,
            "matching_frames_pct": round(match_pct, 6),
            "diff_frame_count": diff_frames,
            "first_diff_frame": first_diff,
            "first_diff_timestamp_s": round(first_diff / float(sr), 6) if first_diff is not None else None,
            "max_lsb_diff": max_lsb_diff,
            "max_ulp_diff": max_ulp_diff,
        }
        if not bit_exact:
            anomalies.append(
                Anomaly(
                    kind="bit_exact_mismatch",
                    severity="critical",
                    timestamp_s=round(first_diff / float(sr), 5) if first_diff is not None else 0.0,
                    details=(
                        f"Bit-Exact Identity failed vs {rp.name}: {match_pct:.4f}% frames match "
                        f"(first_diff_frame={first_diff}, max_ulp_diff={max_ulp_diff})"
                    ),
                )
            )

    return {"metrics": metrics, "anomalies": anomalies}
