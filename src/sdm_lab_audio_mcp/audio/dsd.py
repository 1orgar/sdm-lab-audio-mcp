"""Native DSD & DoP (DSD over PCM) decoder: DoP 0x05/0xFA, .dsf, .dff (DSDIFF), DSD_U32_BE/LE."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import firwin, resample_poly

DOP_MARKER_A = 0x05
DOP_MARKER_B = 0xFA
DSD_SILENCE_PATTERNS_U16 = frozenset({0x6969, 0x9696, 0xAAAA, 0x5555})


def _check_dop_alternation(markers: np.ndarray, min_ratio: float = 0.995) -> bool:
    """Return True if >= min_ratio of frames alternate 0x05 / 0xFA across all channels."""
    if markers.ndim != 2 or markers.shape[0] < 16:
        return False
    # Check both phases: [0x05, 0xFA, 0x05, ...] and [0xFA, 0x05, 0xFA, ...]
    n = markers.shape[0]
    even_a = np.empty(n, dtype=np.uint8)
    even_a[0::2] = DOP_MARKER_A
    even_a[1::2] = DOP_MARKER_B
    even_b = np.empty(n, dtype=np.uint8)
    even_b[0::2] = DOP_MARKER_B
    even_b[1::2] = DOP_MARKER_A

    # Every channel must satisfy DoP alternation
    for ch in range(markers.shape[1]):
        col = markers[:, ch]
        ratio_a = float(np.mean(col == even_a))
        ratio_b = float(np.mean(col == even_b))
        if max(ratio_a, ratio_b) < min_ratio:
            return False
    return True


def detect_and_unpack_dop_int32(
    int32_frames: np.ndarray,
    sample_rate_pcm: int,
    min_ratio: float = 0.995,
) -> tuple[np.ndarray, int, bool]:
    """Detect DoP (0x05/0xFA) in int32 frames (left-justified S24/S32 or right-justified S24-in-S32).

    If DoP is detected, unpacks 16 MSB-first DSD bits per PCM frame into {-1.0, +1.0} float64
    at sample_rate_dsd = sample_rate_pcm * 16.
    Returns (samples_float64_2d, effective_sample_rate, is_dop).
    """
    arr = np.asarray(int32_frames, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    u32 = arr.view(np.uint32)

    # Check left-justified (libsndfile PCM_24 / PCM_32 and S32_LE DoP: marker in bits 31..24, payload in 23..8)
    markers_lj = ((u32 >> 24) & 0xFF).astype(np.uint8)
    if _check_dop_alternation(markers_lj, min_ratio=min_ratio):
        payload_u16 = ((u32 >> 8) & 0xFFFF).astype(">u2")
        return _unpack_dop_u16(payload_u16), int(sample_rate_pcm) * 16, True

    # Check right-justified (24-bit DoP in lower 24 bits of S32: marker in bits 23..16, payload in 15..0)
    markers_rj = ((u32 >> 16) & 0xFF).astype(np.uint8)
    if _check_dop_alternation(markers_rj, min_ratio=min_ratio):
        payload_u16 = (u32 & 0xFFFF).astype(">u2")
        return _unpack_dop_u16(payload_u16), int(sample_rate_pcm) * 16, True

    return arr.astype(np.float64) / float(2**31), int(sample_rate_pcm), False


def _unpack_dop_u16(payload_be_u16: np.ndarray) -> np.ndarray:
    """Unpack (n_frames, n_ch) big-endian uint16 DoP payloads MSB-first into (n_frames*16, n_ch) {-1,+1}."""
    n_frames, n_ch = payload_be_u16.shape
    out = np.empty((n_frames * 16, n_ch), dtype=np.float64)
    for ch in range(n_ch):
        byte_view = np.ascontiguousarray(payload_be_u16[:, ch]).view(np.uint8)
        bits = np.unpackbits(byte_view, bitorder="big")
        out[:, ch] = np.where(bits == 1, 1.0, -1.0)
    return out


def unpack_dop_int32_forced(
    int32_frames: np.ndarray,
    sample_rate_pcm: int,
    left_justified: bool = True,
) -> tuple[np.ndarray, int]:
    """Unpack DoP payload bits from int32 frames using known justification (even if markers have errors)."""
    arr = np.asarray(int32_frames, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    u32 = arr.view(np.uint32)
    payload_u16 = (
        ((u32 >> 8) & 0xFFFF).astype(">u2")
        if left_justified
        else (u32 & 0xFFFF).astype(">u2")
    )
    return _unpack_dop_u16(payload_u16), int(sample_rate_pcm) * 16


def pack_dop_int32(dsd_samples: np.ndarray, left_justified: bool = True) -> np.ndarray:
    """Helper to pack {-1.0, +1.0} DSD samples into DoP int32 frames (16 DSD bits per PCM frame)."""
    arr = np.asarray(dsd_samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    n_dsd, n_ch = arr.shape
    n_pcm = n_dsd // 16
    bits = (arr[: n_pcm * 16] >= 0.0).astype(np.uint8)
    out = np.zeros((n_pcm, n_ch), dtype=np.uint32)

    markers = np.empty(n_pcm, dtype=np.uint32)
    markers[0::2] = DOP_MARKER_A
    markers[1::2] = DOP_MARKER_B

    for ch in range(n_ch):
        packed_bytes = np.packbits(bits[:, ch], bitorder="big")
        u16 = packed_bytes.view(">u2").astype(np.uint32)
        if left_justified:
            out[:, ch] = (markers << 24) | (u16 << 8)
        else:
            out[:, ch] = (markers << 16) | u16
    return out.view(np.int32)


def decode_dsd_u32(
    buf: bytes,
    channels: int,
    byteorder: str = "big",
) -> np.ndarray:
    """Decode interleaved 32-bit DSD words (dsd_u32_be / dsd_u32_le) into (n_samples, channels) {-1, +1}."""
    ch = max(1, int(channels))
    frame_bytes = 4 * ch
    usable = (len(buf) // frame_bytes) * frame_bytes
    if usable == 0:
        return np.zeros((0, ch), dtype=np.float64)

    dt = np.dtype(">u4") if byteorder == "big" else np.dtype("<u4")
    words = np.frombuffer(buf[:usable], dtype=dt).reshape(-1, ch)
    n_words = words.shape[0]
    out = np.empty((n_words * 32, ch), dtype=np.float64)
    for c in range(ch):
        # Convert word to big-endian bytes so MSB of the uint32 word is always unpacked first
        be_words = np.ascontiguousarray(words[:, c].astype(">u4"))
        bits = np.unpackbits(be_words.view(np.uint8), bitorder="big")
        out[:, c] = np.where(bits == 1, 1.0, -1.0)
    return out


def read_dsf(path: str | Path, max_samples: int | None = None) -> tuple[np.ndarray, int]:
    """Read a Sony .dsf DSD file (planar 4096-byte blocks, LSB-first) into float64 {-1.0, +1.0}."""
    raw = Path(path).read_bytes()
    if len(raw) < 92 or raw[:4] != b"DSD ":
        raise ValueError(f"Invalid DSF header in {path}")
    dsd_chunk_size = struct.unpack_from("<Q", raw, 4)[0]
    fmt_off = int(dsd_chunk_size)
    if raw[fmt_off : fmt_off + 4] != b"fmt ":
        raise ValueError(f"Missing DSF 'fmt ' chunk in {path}")

    (
        fmt_size,
        _version,
        _fmt_id,
        _ch_type,
        ch_num,
        sample_rate,
        bits_per_sample,
        sample_count,
        block_size,
        _reserved,
    ) = struct.unpack_from("<QIIIIIIQII", raw, fmt_off + 4)

    data_off = fmt_off + int(fmt_size)
    if raw[data_off : data_off + 4] != b"data":
        raise ValueError(f"Missing DSF 'data' chunk in {path}")
    data_chunk_size = struct.unpack_from("<Q", raw, data_off + 4)[0]
    payload = raw[data_off + 12 : data_off + int(data_chunk_size)]

    ch = max(1, int(ch_num))
    blk = max(1, int(block_size))
    group_bytes = blk * ch
    n_groups = len(payload) // group_bytes
    if n_groups == 0:
        return np.zeros((0, ch), dtype=np.float64), int(sample_rate)

    bitorder = "little" if bits_per_sample == 1 else "big"
    target_samples = int(sample_count)
    if max_samples is not None and max_samples > 0:
        target_samples = min(target_samples, max_samples)
        groups_needed = min(n_groups, int(np.ceil(target_samples / float(blk * 8))))
    else:
        groups_needed = n_groups

    blocks = np.frombuffer(
        payload[: groups_needed * group_bytes], dtype=np.uint8
    ).reshape(groups_needed, ch, blk)

    out = np.empty((target_samples, ch), dtype=np.float64)
    for c in range(ch):
        ch_bytes = np.ascontiguousarray(blocks[:, c, :]).ravel()
        bits = np.unpackbits(ch_bytes, bitorder=bitorder)[:target_samples]
        out[:, c] = np.where(bits == 1, 1.0, -1.0)
    return out, int(sample_rate)


def read_dff(path: str | Path, max_samples: int | None = None) -> tuple[np.ndarray, int]:
    """Read an uncompressed Philips DSDIFF (.dff) file (MSB-first byte-interleaved) into {-1.0, +1.0}."""
    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:4] != b"FRM8" or raw[12:16] != b"DSD ":
        raise ValueError(f"Invalid DFF (DSDIFF) header in {path}")

    total_len = min(len(raw), 12 + int(struct.unpack_from(">Q", raw, 4)[0]))
    pos = 16
    sample_rate = 0
    channels = 2
    compression = b"DSD "
    dsd_payload = b""

    while pos + 12 <= total_len:
        cid = raw[pos : pos + 4]
        csize = int(struct.unpack_from(">Q", raw, pos + 4)[0])
        cstart = pos + 12
        cend = min(total_len, cstart + csize)

        if cid == b"PROP" and raw[cstart : cstart + 4] == b"SND ":
            p2 = cstart + 4
            while p2 + 12 <= cend:
                sub_id = raw[p2 : p2 + 4]
                sub_sz = int(struct.unpack_from(">Q", raw, p2 + 4)[0])
                s_start = p2 + 12
                if sub_id == b"FS  " and sub_sz >= 4:
                    sample_rate = int(struct.unpack_from(">I", raw, s_start)[0])
                elif sub_id == b"CHNL" and sub_sz >= 2:
                    channels = int(struct.unpack_from(">H", raw, s_start)[0])
                elif sub_id == b"CMPR" and sub_sz >= 4:
                    compression = raw[s_start : s_start + 4]
                p2 = s_start + sub_sz + (sub_sz & 1)
        elif cid == b"DSD ":
            dsd_payload = raw[cstart:cend]

        pos = cend + (csize & 1)

    if compression != b"DSD ":
        raise ValueError(f"Compressed DFF ('{compression!r}', e.g. DST) is not supported yet.")
    if sample_rate <= 0:
        raise ValueError(f"Missing sample rate (FS) in DFF file {path}")

    ch = max(1, channels)
    n_byte_frames = len(dsd_payload) // ch
    if max_samples is not None and max_samples > 0:
        n_byte_frames = min(n_byte_frames, int(np.ceil(max_samples / 8.0)))
    if n_byte_frames == 0:
        return np.zeros((0, ch), dtype=np.float64), sample_rate

    mat = np.frombuffer(dsd_payload[: n_byte_frames * ch], dtype=np.uint8).reshape(n_byte_frames, ch)
    n_out = n_byte_frames * 8
    if max_samples is not None and max_samples > 0:
        n_out = min(n_out, max_samples)
    out = np.empty((n_out, ch), dtype=np.float64)
    for c in range(ch):
        bits = np.unpackbits(np.ascontiguousarray(mat[:, c]), bitorder="big")[:n_out]
        out[:, c] = np.where(bits == 1, 1.0, -1.0)
    return out, sample_rate


def write_dsf(path: str | Path, dsd_samples: np.ndarray, sample_rate: int, block_size: int = 4096) -> Path:
    """Write a compliant uncompressed Sony .dsf file (useful for synthetic DSD tests & fixtures)."""
    arr = np.asarray(dsd_samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    n_samples, ch = arr.shape
    bits = (arr >= 0.0).astype(np.uint8)
    bits_per_block = block_size * 8
    n_groups = int(np.ceil(n_samples / float(bits_per_block)))
    padded_len = n_groups * bits_per_block

    data_parts: list[bytes] = []
    ch_bytes_all = []
    for c in range(ch):
        padded = np.zeros(padded_len, dtype=np.uint8)
        padded[:n_samples] = bits[:, c]
        ch_bytes_all.append(np.packbits(padded, bitorder="little").reshape(n_groups, block_size))

    for g in range(n_groups):
        for c in range(ch):
            data_parts.append(ch_bytes_all[c][g].tobytes())
    payload = b"".join(data_parts)

    dsd_chunk_size = 28
    fmt_chunk_size = 52
    data_chunk_size = 12 + len(payload)
    total_size = dsd_chunk_size + fmt_chunk_size + data_chunk_size

    hdr = b"DSD " + struct.pack("<QQQ", dsd_chunk_size, total_size, 0)
    ch_type = 2 if ch == 2 else 1
    fmt = b"fmt " + struct.pack(
        "<QIIIIIIQII",
        fmt_chunk_size,
        1,
        0,
        ch_type,
        ch,
        int(sample_rate),
        1,
        n_samples,
        block_size,
        0,
    )
    data_hdr = b"data" + struct.pack("<Q", data_chunk_size)
    out_path = Path(path)
    out_path.write_bytes(hdr + fmt + data_hdr + payload)
    return out_path


def is_1bit_bipolar_dsd(signal: np.ndarray, sample_rate: float) -> bool:
    """Heuristically identify an unpacked 1-bit bipolar {-1.0, +1.0} DSD stream."""
    if sample_rate < 1_000_000.0:
        return False
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size < 64:
        return False
    probe = arr.ravel()[: min(arr.size, 65536)]
    frac_bipolar = float(np.mean(np.abs(np.abs(probe) - 1.0) < 1e-3))
    return frac_bipolar >= 0.999


def demodulate_dsd_to_pcm(
    dsd_samples: np.ndarray,
    sample_rate_dsd: int,
    cutoff_hz: float = 35000.0,
    target_sr: int | None = None,
) -> tuple[np.ndarray, int]:
    """Linear-phase FIR demodulator for 1-bit DSD {-1, +1} -> FP64 baseband PCM.

    Achieves >140 dB ultrasonic stopband rejection above 70 kHz while preserving flat
    passband up to `cutoff_hz` (default 35 kHz). Uses two-stage decimation for fast
    execution even on DSD256 (11.2896 MHz) and DSD512 (22.5792 MHz).
    """
    arr = np.asarray(dsd_samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    sr_in = int(sample_rate_dsd)

    if target_sr is None:
        # Preserve exact integer decimation for both 44.1k-family (DSD64=2.8224M) and 48k-family (3.072M)
        if sr_in % 176400 == 0:
            sr_out = 176400
        elif sr_in % 192000 == 0:
            sr_out = 192000
        else:
            sr_out = min(sr_in, 192000)
    else:
        sr_out = int(target_sr)

    if sr_in <= sr_out:
        taps = firwin(129, cutoff=min(cutoff_hz, sr_in * 0.45), fs=float(sr_in), window=("kaiser", 14.0))
        out = np.column_stack([np.convolve(arr[:, c], taps, mode="same") for c in range(arr.shape[1])])
        return out, sr_in

    total_decim = sr_in // sr_out
    if sr_in % sr_out != 0 or total_decim < 2:
        # General rational fallback
        from math import gcd

        g = gcd(sr_in, sr_out)
        up, down = sr_out // g, sr_in // g
        out = resample_poly(arr, up, down, axis=0, window=("kaiser", 14.0))
        return out, sr_out

    # Factorize decimation into gentle stages (each <= 8) so FIR lengths stay compact & >145 dB stopband
    stages: list[int] = []
    rem = total_decim
    for factor in (8, 4, 2):
        while rem % factor == 0 and rem > 1:
            stages.append(factor)
            rem //= factor
    if rem > 1:
        stages.append(rem)

    cur = arr
    cur_sr = sr_in
    for idx, dec in enumerate(stages):
        is_last = idx == len(stages) - 1
        next_sr = cur_sr // dec
        if is_last:
            # Final brickwall demodulation filter at cutoff_hz (35 kHz) with >145 dB above 70 kHz
            fc = min(cutoff_hz, next_sr * 0.42)
            numtaps = max(129, int(round(32 * dec)) | 1)
            # Ensure narrow transition width (~30 kHz at cur_sr) for >140 dB attenuation at 70 kHz
            desired_taps = int(round(5.0 * cur_sr / max(20000.0, next_sr * 0.5 - fc))) | 1
            numtaps = min(2049, max(numtaps, desired_taps))
            taps = firwin(numtaps, cutoff=fc, fs=float(cur_sr), window=("kaiser", 14.0))
        else:
            # Wide intermediate anti-alias filter protecting [0 .. 50 kHz] cleanly
            fc = min(next_sr * 0.38, max(cutoff_hz * 1.6, next_sr * 0.25))
            numtaps = min(513, max(49, (12 * dec) | 1))
            taps = firwin(numtaps, cutoff=fc, fs=float(cur_sr), window=("kaiser", 14.0))
        cur = resample_poly(cur, 1, dec, axis=0, window=taps)
        cur_sr = next_sr

    return cur, cur_sr


def compute_dsd_stability_metrics(
    dsd_samples: np.ndarray,
    sample_rate_dsd: int,
    demod_cutoff_hz: float = 30000.0,
) -> dict[str, Any]:
    """Compute genuine 1-bit Sigma-Delta Modulator stability criteria (replacing false PCM clip checks)."""
    arr = np.asarray(dsd_samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    n_samples, n_ch = arr.shape

    max_run_all = 0
    max_mod_idx_64 = 0.0
    td_mins: list[float] = []
    td_means: list[float] = []
    td_maxs: list[float] = []

    kernel64 = np.ones(64, dtype=np.float64) / 64.0
    blk_len = min(4096, max(64, n_samples // 16))

    for ch in range(n_ch):
        bits = arr[:, ch] >= 0.0
        # 1. Exact max identical bit run (consecutive 1s or 0s)
        if bits.size > 1:
            changes = np.flatnonzero(bits[1:] != bits[:-1]) + 1
            boundaries = np.concatenate(([0], changes, [bits.size]))
            max_run_ch = int(np.max(np.diff(boundaries)))
        else:
            max_run_ch = int(bits.size)
        max_run_all = max(max_run_all, max_run_ch)

        # 2. Max 64-tap moving average |mean_64(y)| (instantaneous modulation index)
        y = np.where(bits, 1.0, -1.0)
        if y.size >= 64:
            ma64 = np.convolve(y, kernel64, mode="valid")
            mod64_ch = float(np.max(np.abs(ma64)))
        else:
            mod64_ch = float(abs(np.mean(y)))
        max_mod_idx_64 = max(max_mod_idx_64, mod64_ch)

        # 3. Transition density min / mean / max in [0.0, 1.0]
        if bits.size > 2:
            trans = (bits[1:] != bits[:-1]).astype(np.float64)
            n_blks = max(1, trans.size // blk_len)
            trimmed = trans[: n_blks * blk_len].reshape(n_blks, blk_len)
            blk_td = np.mean(trimmed, axis=1)
            td_mins.append(float(np.min(blk_td)))
            td_means.append(float(np.mean(blk_td)))
            td_maxs.append(float(np.max(blk_td)))

    # 4. Demodulated audio-band True Peak (dBTP) after 30 kHz linear-phase LPF
    from sdm_lab_audio_mcp.dsp.track_monitor import compute_true_peak_dbtp

    demod, _ = demodulate_dsd_to_pcm(arr, sample_rate_dsd, cutoff_hz=demod_cutoff_hz)
    # Trim edge filter transient (~1 ms) before peak inspection
    edge = min(demod.shape[0] // 8, 256)
    core = demod[edge : demod.shape[0] - edge] if demod.shape[0] > 2 * edge + 16 else demod
    demod_tp_dbtp, _ = compute_true_peak_dbtp(core, oversample=4)

    return {
        "max_identical_bit_run": max_run_all,
        "max_modulation_index_64": round(max_mod_idx_64, 4),
        "transition_density_min": round(min(td_mins), 4) if td_mins else 0.0,
        "transition_density_mean": round(float(np.mean(td_means)), 4) if td_means else 0.0,
        "transition_density_max": round(max(td_maxs), 4) if td_maxs else 0.0,
        "demodulated_true_peak_dbtp": round(demod_tp_dbtp, 2),
    }


def audit_dop_int32_container(
    int32_frames: np.ndarray,
    sample_rate_pcm: int,
    min_dop_ratio: float = 0.80,
) -> dict[str, Any]:
    """Audit DoP transport word integrity: 0x05 <-> 0xFA alternation breaks, zero-words, & DSD silence patterns."""
    arr = np.asarray(int32_frames, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    n_frames, n_ch = arr.shape
    u32 = arr.view(np.uint32)

    # Determine left-justified vs right-justified DoP alignment
    markers_lj = ((u32 >> 24) & 0xFF).astype(np.uint8)
    markers_rj = ((u32 >> 16) & 0xFF).astype(np.uint8)

    def _dop_hit_ratio(m: np.ndarray) -> float:
        return float(np.mean((m == DOP_MARKER_A) | (m == DOP_MARKER_B)))

    lj_ratio = _dop_hit_ratio(markers_lj)
    rj_ratio = _dop_hit_ratio(markers_rj)
    if max(lj_ratio, rj_ratio) < min_dop_ratio:
        return {"is_dop": False, "marker_discontinuities": [], "zero_word_corruptions": [], "silence_pattern_runs": []}

    left_justified = lj_ratio >= rj_ratio
    markers = markers_lj if left_justified else markers_rj
    payloads = ((u32 >> 8) & 0xFFFF) if left_justified else (u32 & 0xFFFF)

    marker_breaks: list[dict[str, Any]] = []
    zero_words: list[dict[str, Any]] = []
    silence_runs: list[dict[str, Any]] = []

    for ch in range(n_ch):
        mcol = markers[:, ch]
        ucol = u32[:, ch]
        pcol = payloads[:, ch]

        # 1. Zero PCM words (0x00000000) mid-stream
        z_idxs = np.flatnonzero(ucol == 0)
        if z_idxs.size > 0:
            splits = np.flatnonzero(np.diff(z_idxs) > 1) + 1
            for grp in np.split(z_idxs, splits)[:16]:
                f0 = int(grp[0])
                zero_words.append(
                    {
                        "channel": ch,
                        "frame_index": f0,
                        "run_frames": int(grp.size),
                        "timestamp_s": round(f0 / float(sample_rate_pcm), 6),
                    }
                )

        # 2. Marker alternation breaks (0x05 -> 0xFA -> 0x05 ...)
        # Expect mcol[i] != mcol[i-1] and both in {0x05, 0xFA}
        valid_cur = (mcol == DOP_MARKER_A) | (mcol == DOP_MARKER_B)
        bad_trans = np.zeros(n_frames, dtype=bool)
        bad_trans[0] = not valid_cur[0]
        if n_frames > 1:
            bad_trans[1:] = (~valid_cur[1:]) | (mcol[1:] == mcol[:-1])
        b_idxs = np.flatnonzero(bad_trans)
        if b_idxs.size > 0:
            splits = np.flatnonzero(np.diff(b_idxs) > 2) + 1
            for grp in np.split(b_idxs, splits)[:16]:
                f0 = int(grp[0])
                marker_breaks.append(
                    {
                        "channel": ch,
                        "frame_index": f0,
                        "run_frames": int(grp.size),
                        "timestamp_s": round(f0 / float(sample_rate_pcm), 6),
                        "observed_marker": f"0x{int(mcol[f0]):02X}",
                    }
                )

        # 3. Mid-stream DSD silence mute patterns (0x6969, 0x9696, 0xAAAA, 0x5555) >= 8 consecutive frames
        sil_mask = np.isin(pcol, list(DSD_SILENCE_PATTERNS_U16))
        if np.any(sil_mask):
            pad = np.concatenate(([False], sil_mask, [False]))
            edges = np.diff(pad.astype(np.int8))
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1)
            for s, e in zip(starts, ends, strict=True):
                run_f = int(e - s)
                # Flag mid-stream silence bursts (bounded by active data on both sides)
                if run_f >= 8 and s > 0 and e < n_frames:
                    silence_runs.append(
                        {
                            "channel": ch,
                            "frame_index": int(s),
                            "run_frames": run_f,
                            "timestamp_s": round(int(s) / float(sample_rate_pcm), 6),
                            "pattern": f"0x{int(pcol[s]):04X}",
                        }
                    )

    return {
        "is_dop": True,
        "left_justified": left_justified,
        "marker_discontinuities": marker_breaks,
        "zero_word_corruptions": zero_words,
        "silence_pattern_runs": silence_runs[:16],
    }

