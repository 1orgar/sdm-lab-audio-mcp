"""Native DSD & DoP (DSD over PCM) decoder: DoP 0x05/0xFA, .dsf, .dff (DSDIFF), DSD_U32_BE/LE."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

DOP_MARKER_A = 0x05
DOP_MARKER_B = 0xFA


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
