"""Universal multi-probe capture engine for arbitrary macOS audio-chain tap points.

Supports attaching named probes at any stage of an audio pipeline:
- CoreAudio input / loopback devices (BlackHole, audio interfaces)
- Hardware ADCs (E1DA Cosmos ADC / ADCiso / ADC DM)
- macOS 14.2+/15+ CoreAudio Process / Device / Global Taps (with clock anchor & capture-multi alignment)
- Internal DSP chain stage pipes (Named FIFO, Unix domain socket, UDP raw PCM/DoP/DSD stream)
- Internal DSP chain stage lock-free POSIX Shared Memory ring (dsp_tap_shm: shm:///sdm_probe_<name>)
- Internal DSP chain stage files (WAV/FLAC with DoP auto-detect, .dsf, .dff, .npy, raw .f32/.f64/.s32/.s16/dsd_u32)
"""

from __future__ import annotations

import io
import json
import os
import platform
import select
import socket
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from sdm_lab_audio_mcp.audio.coreaudio_watch import CoreAudioWatcher
from sdm_lab_audio_mcp.audio.devices import _import_sounddevice, resolve_device_id
from sdm_lab_audio_mcp.audio.dsd import (
    decode_dsd_u32,
    detect_and_unpack_dop_int32,
    read_dff,
    read_dsf,
)
from sdm_lab_audio_mcp.audio.linux_tap import LinuxTapRecorder, capture_linux_tap
from sdm_lab_audio_mcp.audio.macos_tap import (
    CoreAudioTapRecorder,
    capture_coreaudio_tap,
    capture_coreaudio_taps_multi,
)
from sdm_lab_audio_mcp.audio.windows_tap import WindowsTapRecorder, capture_windows_tap
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d
from sdm_lab_audio_mcp.models import (
    CoreAudioEvent,
    ProbeConfig,
    SessionInfo,
    utc_now_iso,
)

RAW_DTYPE_MAP: dict[str, tuple[np.dtype[Any], float]] = {
    "float32": (np.dtype("<f4"), 1.0),
    "f32": (np.dtype("<f4"), 1.0),
    "float64": (np.dtype("<f8"), 1.0),
    "f64": (np.dtype("<f8"), 1.0),
    "int32": (np.dtype("<i4"), float(2**31)),
    "s32": (np.dtype("<i4"), float(2**31)),
    "int16": (np.dtype("<i2"), float(2**15)),
    "s16": (np.dtype("<i2"), float(2**15)),
}

# Lock-Free POSIX SHM Ring Buffer 64-byte header contract:
#   magic (uint32 = 0x53444D50 'SDMP')
#   version (uint32 = 1)
#   sample_rate (uint32)
#   channels (uint16)
#   dtype_code (uint16: 1=f32, 2=f64, 3=s32, 4=dop32, 5=dsd_u32)
#   capacity_frames (uint64)
#   write_frame_cursor (uint64)
#   stream_generation (uint64)
#   reserved (24 bytes) -> total 64 bytes
SHM_MAGIC = 0x53444D50
SHM_VERSION = 1
SHM_HEADER_STRUCT = struct.Struct("<IIIHHQQQ24x")
assert SHM_HEADER_STRUCT.size == 64

SHM_DTYPE_CODE_TO_NAME: dict[int, str] = {
    1: "float32",
    2: "float64",
    3: "int32",
    4: "dop32",
    5: "dsd_u32_be",
}
SHM_NAME_TO_DTYPE_CODE: dict[str, int] = {
    "float32": 1,
    "f32": 1,
    "float64": 2,
    "f64": 2,
    "int32": 3,
    "s32": 3,
    "dop32": 4,
    "dsd_u32": 5,
    "dsd_u32_be": 5,
    "dsd_u32_le": 5,
}

COREAUDIO_TAP_TYPES = frozenset(
    {"coreaudio_process_tap", "coreaudio_device_tap", "coreaudio_global_tap"}
)
LINUX_TAP_TYPES = frozenset({"pipewire_tap", "pulseaudio_tap", "alsa_capture"})
WINDOWS_TAP_TYPES = frozenset({"wasapi_loopback", "wasapi_process_tap"})
GENERIC_TAP_TYPES = frozenset({"process_tap", "device_tap", "global_tap"})


def resolve_effective_source_type(source_type: str) -> str:
    """Resolve platform-neutral aliases (audio_input, process_tap, device_tap, global_tap) for the current OS."""
    if source_type == "audio_input":
        return "coreaudio_input"
    if source_type in GENERIC_TAP_TYPES:
        sys_name = platform.system()
        if sys_name == "Darwin":
            return f"coreaudio_{source_type}"
        if sys_name == "Linux":
            return "pipewire_tap"
        if sys_name == "Windows":
            return "wasapi_process_tap" if source_type == "process_tap" else "wasapi_loopback"
    return source_type


def _normalize_shm_name(endpoint: str) -> str:
    ep = endpoint.strip()
    if ep.startswith("shm://"):
        ep = ep[len("shm://") :]
    return ep.lstrip("/")


def _frame_bytes_for_dtype(dtype_name: str, channels: int) -> int:
    key = dtype_name.lower().strip()
    if key in ("dop32", "dsd_u32", "dsd_u32_be", "dsd_u32_le"):
        return 4 * max(1, channels)
    if key in RAW_DTYPE_MAP:
        return RAW_DTYPE_MAP[key][0].itemsize * max(1, channels)
    raise ValueError(f"Unsupported dtype '{dtype_name}'.")


def _decode_raw_stream(
    buf: bytes,
    channels: int,
    dtype_name: str,
    sample_rate: int,
) -> tuple[np.ndarray, int, str]:
    """Decode raw PCM / DoP / DSD_U32 byte stream -> (float64 2D array, effective_sr, encoding)."""
    key = dtype_name.lower().strip()
    ch = max(1, int(channels))

    if key in ("dsd_u32", "dsd_u32_be"):
        return decode_dsd_u32(buf, channels=ch, byteorder="big"), int(sample_rate), "dsd_u32_be"
    if key == "dsd_u32_le":
        return decode_dsd_u32(buf, channels=ch, byteorder="little"), int(sample_rate), "dsd_u32_le"

    if key in ("int32", "s32", "dop32"):
        frame_bytes = 4 * ch
        usable = (len(buf) // frame_bytes) * frame_bytes
        if usable == 0:
            return np.zeros((0, ch), dtype=np.float64), int(sample_rate), "pcm"
        i32 = np.frombuffer(buf[:usable], dtype="<i4").reshape(-1, ch)
        samples, eff_sr, is_dop = detect_and_unpack_dop_int32(i32, int(sample_rate))
        if is_dop:
            return ensure_2d(samples), eff_sr, "dop"
        return ensure_2d(samples), int(sample_rate), "pcm"

    if key not in RAW_DTYPE_MAP:
        raise ValueError(
            f"Unsupported raw dtype '{dtype_name}'. "
            "Use float32, float64, int32, int16, dop32, dsd_u32_be, or dsd_u32_le."
        )
    dt, scale = RAW_DTYPE_MAP[key]
    frame_bytes = dt.itemsize * ch
    usable = (len(buf) // frame_bytes) * frame_bytes
    if usable == 0:
        return np.zeros((0, ch), dtype=np.float64), int(sample_rate), "pcm"
    arr = np.frombuffer(buf[:usable], dtype=dt).astype(np.float64) / scale
    return arr.reshape(-1, ch), int(sample_rate), "pcm"


class ShmRingWriter:
    """Reference POSIX Shared Memory Ring writer matching the 64-byte SDMP v1 contract."""

    def __init__(
        self,
        name: str,
        sample_rate: int,
        channels: int = 2,
        dtype: str = "float32",
        capacity_frames: int = 131072,
    ) -> None:
        self.name = _normalize_shm_name(name)
        self.sample_rate = int(sample_rate)
        self.channels = max(1, int(channels))
        self.dtype_name = dtype.lower().strip()
        if self.dtype_name not in SHM_NAME_TO_DTYPE_CODE:
            raise ValueError(f"Unsupported SHM dtype '{dtype}'")
        self.dtype_code = SHM_NAME_TO_DTYPE_CODE[self.dtype_name]
        self.capacity_frames = int(capacity_frames)
        self.frame_bytes = _frame_bytes_for_dtype(self.dtype_name, self.channels)
        self.write_cursor = 0
        self.generation = 1

        total_bytes = SHM_HEADER_STRUCT.size + self.capacity_frames * self.frame_bytes
        try:
            old = shared_memory.SharedMemory(name=self.name, create=False)
            old.close()
            old.unlink()
        except FileNotFoundError:
            pass
        self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
        self._write_header()

    def _write_header(self) -> None:
        SHM_HEADER_STRUCT.pack_into(
            self._shm.buf,
            0,
            SHM_MAGIC,
            SHM_VERSION,
            self.sample_rate,
            self.channels,
            self.dtype_code,
            self.capacity_frames,
            self.write_cursor,
            self.generation,
        )

    def write_bytes(self, raw_frames: bytes) -> int:
        n_frames = len(raw_frames) // self.frame_bytes
        if n_frames <= 0:
            return 0
        data_mv = self._shm.buf[SHM_HEADER_STRUCT.size :]
        try:
            start_idx = self.write_cursor % self.capacity_frames
            first_frames = min(n_frames, self.capacity_frames - start_idx)
            first_bytes = first_frames * self.frame_bytes
            b_off = start_idx * self.frame_bytes
            data_mv[b_off : b_off + first_bytes] = raw_frames[:first_bytes]
            rem_frames = n_frames - first_frames
            if rem_frames > 0:
                rem_bytes = rem_frames * self.frame_bytes
                data_mv[0:rem_bytes] = raw_frames[first_bytes : first_bytes + rem_bytes]
        finally:
            data_mv.release()
        self.write_cursor += n_frames
        self._write_header()
        return n_frames

    def bump_generation(self, new_sample_rate: int | None = None) -> None:
        if new_sample_rate is not None:
            self.sample_rate = int(new_sample_rate)
        self.generation += 1
        self._write_header()

    def close(self, unlink: bool = True) -> None:
        try:
            self._shm.close()
        finally:
            if unlink:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass


def _capture_from_dsp_shm(
    probe: ProbeConfig,
    duration_s: float,
    stop_event: threading.Event | None = None,
) -> tuple[np.ndarray, int, str, dict[str, Any]]:
    """Read live frames from a POSIX Shared Memory Ring (`shm:///sdm_probe_<name>`)."""
    if not probe.endpoint:
        raise ValueError(f"Probe '{probe.probe_id}' (dsp_tap_shm) requires 'endpoint' (shm:///...).")
    shm_name = _normalize_shm_name(probe.endpoint)
    shm = shared_memory.SharedMemory(name=shm_name, create=False)
    try:
        (
            magic,
            version,
            sr,
            ch,
            dtype_code,
            cap_frames,
            start_cursor,
            start_gen,
        ) = SHM_HEADER_STRUCT.unpack_from(shm.buf, 0)
        if magic != SHM_MAGIC:
            raise ValueError(f"Invalid SHM magic 0x{magic:08x} (expected 0x{SHM_MAGIC:08x} 'SDMP').")
        if version != SHM_VERSION:
            raise ValueError(f"Unsupported SHM header version {version} (expected {SHM_VERSION}).")
        dtype_name = SHM_DTYPE_CODE_TO_NAME.get(dtype_code)
        if dtype_name is None:
            raise ValueError(f"Unsupported SHM dtype_code={dtype_code}")

        frame_bytes = _frame_bytes_for_dtype(dtype_name, ch)
        target_frames = int(round(duration_s * sr)) if duration_s > 0 else 0
        # If producer already buffered >= target_frames and we're taking a quick snapshot,
        # start from live cursor (or rewind up to target_frames if no new frames arrive shortly).
        read_cursor = start_cursor
        data_mv = shm.buf[SHM_HEADER_STRUCT.size :]
        chunks: list[bytes] = []
        collected_frames = 0
        overflow_events = 0
        gen_changes = 0
        cur_gen = start_gen

        deadline = time.monotonic() + (duration_s + 2.0 if duration_s > 0 else 600.0)
        idle_start = time.monotonic()

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if target_frames > 0 and collected_frames >= target_frames:
                    break
                if time.monotonic() >= deadline:
                    break

                _, _, _, _, _, _, w_cursor, gen = SHM_HEADER_STRUCT.unpack_from(shm.buf, 0)
                if gen != cur_gen:
                    gen_changes += 1
                    cur_gen = gen
                    read_cursor = w_cursor
                    continue

                avail = w_cursor - read_cursor
                if avail <= 0:
                    if collected_frames == 0 and start_cursor > 0 and (time.monotonic() - idle_start) > 0.15:
                        take = min(start_cursor, cap_frames, target_frames or cap_frames)
                        read_cursor = start_cursor - take
                        avail = take
                    else:
                        time.sleep(0.004)
                        continue

                if avail > cap_frames:
                    overflow_events += 1
                    read_cursor = w_cursor - cap_frames
                    avail = cap_frames

                take = min(avail, target_frames - collected_frames) if target_frames > 0 else avail
                start_idx = read_cursor % cap_frames
                first = min(take, cap_frames - start_idx)
                b0 = start_idx * frame_bytes
                chunks.append(bytes(data_mv[b0 : b0 + first * frame_bytes]))
                rem = take - first
                if rem > 0:
                    chunks.append(bytes(data_mv[0 : rem * frame_bytes]))
                read_cursor += take
                collected_frames += take
                idle_start = time.monotonic()
        finally:
            data_mv.release()

        raw = b"".join(chunks)
        samples, eff_sr, enc = _decode_raw_stream(raw, channels=ch, dtype_name=dtype_name, sample_rate=sr)
        meta = {
            "shm_name": shm_name,
            "overflow_events": overflow_events,
            "generation_changes": gen_changes,
            "detected_encoding": enc,
        }
        return samples, eff_sr, enc, meta
    finally:
        shm.close()


def _capture_from_dsp_file(probe: ProbeConfig, duration_s: float) -> tuple[np.ndarray, int, str]:
    """Read a snapshot or trailing window from a DSP stage dump file (.wav/.flac/.dsf/.dff/.npy/raw PCM)."""
    if not probe.endpoint:
        raise ValueError(f"Probe '{probe.probe_id}' (dsp_tap_file) requires 'endpoint' file path.")
    path = Path(probe.endpoint).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"DSP tap file not found for probe '{probe.probe_id}': {path}")

    ext = path.suffix.lower()
    encoding = "pcm"
    if ext == ".dsf":
        max_s = int(round(duration_s * probe.sample_rate)) if (duration_s > 0 and probe.sample_rate) else None
        data, sr_int = read_dsf(path, max_samples=max_s)
        encoding = "dsf"
    elif ext == ".dff":
        max_s = int(round(duration_s * probe.sample_rate)) if (duration_s > 0 and probe.sample_rate) else None
        data, sr_int = read_dff(path, max_samples=max_s)
        encoding = "dff"
    elif ext in (".wav", ".flac", ".aiff", ".aif", ".caf", ".ogg"):
        info = sf.info(str(path))
        if info.subtype in ("PCM_24", "PCM_32"):
            raw_i32, sr_pcm = sf.read(str(path), dtype="int32", always_2d=True)
            data, sr_int, is_dop = detect_and_unpack_dop_int32(raw_i32, int(sr_pcm))
            encoding = "dop" if is_dop else "pcm"
        else:
            data, sr = sf.read(str(path), dtype="float64", always_2d=True)
            sr_int = int(sr)
    elif ext == ".npy":
        if not probe.sample_rate:
            raise ValueError(
                f"Probe '{probe.probe_id}' (.npy file) requires explicit sample_rate."
            )
        data = ensure_2d(np.load(str(path)))
        sr_int = int(probe.sample_rate)
    else:
        if not probe.sample_rate:
            raise ValueError(
                f"Probe '{probe.probe_id}' (raw PCM/DSD file) requires explicit sample_rate."
            )
        ext_key = ext.lstrip(".")
        dtype_hint = (
            ext_key
            if ext_key in (*RAW_DTYPE_MAP.keys(), "dop32", "dsd_u32_be", "dsd_u32_le")
            else probe.dtype
        )
        raw = path.read_bytes()
        data, sr_int, encoding = _decode_raw_stream(
            raw,
            channels=probe.channels,
            dtype_name=dtype_hint,
            sample_rate=int(probe.sample_rate),
        )

    if duration_s > 0:
        max_frames = int(round(duration_s * sr_int))
        if data.shape[0] > max_frames:
            data = data[-max_frames:]
    return ensure_2d(data), sr_int, encoding


def _capture_from_dsp_pipe(
    probe: ProbeConfig,
    duration_s: float,
    stop_event: threading.Event | None = None,
) -> tuple[np.ndarray, int, str]:
    """Capture interleaved raw PCM/DoP/DSD from a DSP stage pipe (FIFO, unix://, or udp://host:port)."""
    if not probe.endpoint:
        raise ValueError(f"Probe '{probe.probe_id}' (dsp_tap_pipe) requires 'endpoint'.")
    if not probe.sample_rate:
        raise ValueError(f"Probe '{probe.probe_id}' (dsp_tap_pipe) requires explicit sample_rate.")

    sr = int(probe.sample_rate)
    ch = max(1, int(probe.channels))
    frame_bytes = _frame_bytes_for_dtype(probe.dtype, ch)
    target_bytes = int(round(duration_s * sr)) * frame_bytes if duration_s > 0 else 0

    ep = probe.endpoint.strip()
    chunks: list[bytes] = []
    total_bytes = 0
    deadline = time.monotonic() + (duration_s + 2.0 if duration_s > 0 else 600.0)

    def _should_stop() -> bool:
        if stop_event is not None and stop_event.is_set():
            return True
        if target_bytes > 0 and total_bytes >= target_bytes:
            return True
        return time.monotonic() >= deadline

    if ep.startswith("udp://"):
        host_port = ep[len("udp://") :]
        host, port_str = host_port.rsplit(":", 1)
        host = host or "127.0.0.1"
        port = int(port_str)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.settimeout(0.1)
        try:
            while not _should_stop():
                try:
                    pkt, _ = sock.recvfrom(65536)
                    if pkt:
                        chunks.append(pkt)
                        total_bytes += len(pkt)
                except TimeoutError:
                    continue
        finally:
            sock.close()
    elif ep.startswith("tcp://"):
        host_port = ep[len("tcp://") :]
        host, port_str = host_port.rsplit(":", 1)
        host = host or "127.0.0.1"
        port = int(port_str)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        sock.connect((host, port))
        sock.settimeout(0.1)
        try:
            while not _should_stop():
                try:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                    total_bytes += len(data)
                except TimeoutError:
                    continue
        finally:
            sock.close()
    elif ep.startswith("unix://"):
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("unix:// sockets are unavailable on this OS; use tcp://host:port or udp://host:port.")
        sock_path = ep[len("unix://") :]
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(2.0)
        sock.connect(sock_path)
        sock.settimeout(0.1)
        try:
            while not _should_stop():
                try:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                    total_bytes += len(data)
                except TimeoutError:
                    continue
        finally:
            sock.close()
    else:
        if not hasattr(os, "O_NONBLOCK"):
            raise RuntimeError(
                "POSIX Named FIFO capture requires macOS/Linux. On Windows, use tcp://host:port, udp://host:port, or dsp_tap_shm."
            )
        fifo_path = Path(ep).expanduser()
        if not fifo_path.exists():
            raise FileNotFoundError(f"DSP tap FIFO not found: {fifo_path}")
        fd = os.open(str(fifo_path), os.O_RDONLY | os.O_NONBLOCK)
        try:
            while not _should_stop():
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                try:
                    data = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                if not data:
                    if total_bytes > 0:
                        break
                    time.sleep(0.02)
                    continue
                chunks.append(data)
                total_bytes += len(data)
        finally:
            os.close(fd)

    buf = b"".join(chunks)
    if target_bytes > 0 and len(buf) > target_bytes:
        buf = buf[:target_bytes]
    return _decode_raw_stream(buf, channels=ch, dtype_name=probe.dtype, sample_rate=sr)


def _parse_streaming_wav_fallback(raw: bytes) -> tuple[np.ndarray, int, str] | None:
    """Decode an unbounded/live HTTP RIFF/WAV stream when libsndfile rejects 0xFFFFFFFF sizes."""
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    pos = 12
    audio_fmt = 1
    channels = 2
    sample_rate = 48000
    bits_per_sample = 16
    data_payload: bytes | None = None

    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = int(struct.unpack_from("<I", raw, pos + 4)[0])
        cstart = pos + 8
        if cid == b"fmt " and cstart + 16 <= len(raw):
            audio_fmt, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", raw, cstart)
            pos = cstart + csize + (csize & 1)
        elif cid == b"data":
            data_payload = raw[cstart : (cstart + csize if csize not in (0, 0xFFFFFFFF, 0x7FFFFFFF) else len(raw))]
            break
        else:
            if csize in (0xFFFFFFFF, 0x7FFFFFFF) or cstart + csize > len(raw):
                break
            pos = cstart + csize + (csize & 1)

    if not data_payload:
        return None

    if audio_fmt == 3 and bits_per_sample == 32:
        return _decode_raw_stream(data_payload, channels=channels, dtype_name="float32", sample_rate=sample_rate)
    if audio_fmt == 3 and bits_per_sample == 64:
        return _decode_raw_stream(data_payload, channels=channels, dtype_name="float64", sample_rate=sample_rate)
    if audio_fmt == 1 and bits_per_sample == 32:
        return _decode_raw_stream(data_payload, channels=channels, dtype_name="int32", sample_rate=sample_rate)
    if audio_fmt == 1 and bits_per_sample == 16:
        return _decode_raw_stream(data_payload, channels=channels, dtype_name="int16", sample_rate=sample_rate)
    if audio_fmt == 1 and bits_per_sample == 24:
        # Unpack packed 24-bit little-endian into left-justified int32 (preserving DoP markers in top byte!)
        frame_bytes = 3 * channels
        usable = (len(data_payload) // frame_bytes) * frame_bytes
        if usable == 0:
            return np.zeros((0, channels), dtype=np.float64), sample_rate, "pcm"
        b3 = np.frombuffer(data_payload[:usable], dtype=np.uint8).reshape(-1, 3)
        u32 = (
            (b3[:, 0].astype(np.uint32) << 8)
            | (b3[:, 1].astype(np.uint32) << 16)
            | (b3[:, 2].astype(np.uint32) << 24)
        )
        i32 = u32.view(np.int32).reshape(-1, channels)
        samples, eff_sr, is_dop = detect_and_unpack_dop_int32(i32, sample_rate)
        return ensure_2d(samples), eff_sr, ("dop" if is_dop else "pcm")
    return None


def _capture_from_http_stream(
    probe: ProbeConfig,
    duration_s: float,
    url_override: str | None = None,
    timeout_s: float = 8.0,
) -> tuple[np.ndarray, int, str, dict[str, Any]]:
    """Capture audio from an HTTP/UPnP audio stream (.wav/.flac/.dsf/.dff or raw PCM/DoP/DSD)."""
    url = (url_override or probe.endpoint or "").strip()
    if not url:
        raise ValueError(f"Probe '{probe.probe_id}' (http_stream) requires an HTTP(S) URL in 'endpoint'.")

    sr_hint = int(probe.sample_rate or 48000)
    ch_hint = max(1, int(probe.channels))
    # Cap download bytes generously for live infinite streams (allow up to 64 MB or ~duration_s + header)
    est_bps = max(4 * ch_hint * sr_hint, 384_000)
    max_bytes = min(64 * 1024 * 1024, max(256 * 1024, int(est_bps * max(duration_s, 1.0) * 1.5) + 65536))

    req = urllib.request.Request(url, headers={"User-Agent": "sdm-lab-audio-mcp/0.4"})
    chunks: list[bytes] = []
    total_read = 0
    content_type = ""
    t_deadline = time.monotonic() + max(timeout_s, duration_s + 4.0)

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        content_type = str(resp.headers.get("Content-Type", ""))
        while total_read < max_bytes and time.monotonic() < t_deadline:
            block = resp.read(min(65536, max_bytes - total_read))
            if not block:
                break
            chunks.append(block)
            total_read += len(block)

    raw = b"".join(chunks)
    if not raw:
        raise RuntimeError(f"HTTP audio stream returned 0 bytes from {url}")

    parsed_path = urllib.parse.urlparse(url).path.lower()
    ext = Path(parsed_path).suffix.lower()

    if raw[:4] == b"DSD " or ext == ".dsf":
        with tempfile.NamedTemporaryFile(suffix=".dsf", delete=False) as tf:
            tf.write(raw)
            tmp_p = Path(tf.name)
        try:
            data, sr_out = read_dsf(tmp_p)
            enc = "dsf"
        finally:
            tmp_p.unlink(missing_ok=True)
    elif raw[:4] == b"FRM8" or ext == ".dff":
        with tempfile.NamedTemporaryFile(suffix=".dff", delete=False) as tf:
            tf.write(raw)
            tmp_p = Path(tf.name)
        try:
            data, sr_out = read_dff(tmp_p)
            enc = "dff"
        finally:
            tmp_p.unlink(missing_ok=True)
    elif raw[:4] == b"RIFF" or raw[:4] == b"fLaC" or raw[:4] == b"FORM" or ext in (".wav", ".flac", ".aiff"):
        try:
            bio = io.BytesIO(raw)
            info = sf.info(bio)
            bio.seek(0)
            if info.subtype in ("PCM_24", "PCM_32"):
                raw_i32, sr_pcm = sf.read(bio, dtype="int32", always_2d=True)
                data, sr_out, is_dop = detect_and_unpack_dop_int32(raw_i32, int(sr_pcm))
                enc = "dop" if is_dop else "pcm"
            else:
                data, sr_r = sf.read(bio, dtype="float64", always_2d=True)
                sr_out = int(sr_r)
                enc = "pcm"
        except Exception:
            fb = _parse_streaming_wav_fallback(raw)
            if fb is None:
                raise
            data, sr_out, enc = fb
    else:
        data, sr_out, enc = _decode_raw_stream(
            raw,
            channels=ch_hint,
            dtype_name=probe.dtype,
            sample_rate=sr_hint,
        )

    data = ensure_2d(data)
    if duration_s > 0:
        max_frames = int(round(duration_s * sr_out))
        if data.shape[0] > max_frames:
            data = data[:max_frames]

    meta = {
        "http_url": url,
        "content_type": content_type,
        "bytes_read": total_read,
        "detected_encoding": enc,
    }
    return data, int(sr_out), enc, meta


def _capture_from_sdm_ctl_remote(
    probe: ProbeConfig,
    duration_s: float,
    timeout_s: float = 6.0,
) -> tuple[np.ndarray, int, str, dict[str, Any]]:
    """Query `sdm-ctl` HTTP `/api/v1/status` (ALSA hw_params) and optionally pull live ring-buffer audio."""
    ep = (probe.endpoint or "").strip()
    if not ep:
        raise ValueError(
            f"Probe '{probe.probe_id}' (sdm_ctl_remote) requires 'endpoint' (e.g. 'http://10.10.30.22' or '.../api/v1/status')."
        )
    if not ep.startswith(("http://", "https://")):
        ep = f"http://{ep}"

    parsed = urllib.parse.urlparse(ep)
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    status_url = ep if parsed.path.rstrip("/").endswith("/status") else f"{base_url}/api/v1/status"

    req = urllib.request.Request(status_url, headers={"User-Agent": "sdm-lab-audio-mcp/0.4"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status_payload = json.loads(resp.read().decode("utf-8"))

    # Normalize ALSA hw_params dict from either nested `alsa_hw_params`/`hw_params` or top-level keys
    hw_params: dict[str, Any] = (
        status_payload.get("alsa_hw_params")
        or status_payload.get("hw_params")
        or status_payload.get("alsa")
        or status_payload
    )
    alsa_rate = hw_params.get("rate") or hw_params.get("sample_rate")
    alsa_format = hw_params.get("format")
    alsa_access = hw_params.get("access")
    alsa_xruns = int(hw_params.get("xruns", status_payload.get("xruns", 0)) or 0)
    dop_active = bool(hw_params.get("dop_active", status_payload.get("dop_active", False)))

    # Resolve stream/capture URL (from status payload or default `/api/v1/capture?duration_s=...`)
    stream_url = (
        status_payload.get("capture_url")
        or status_payload.get("stream_url")
        or f"{base_url}/api/v1/capture?duration_s={duration_s:.2f}"
    )
    if isinstance(stream_url, str) and stream_url.startswith("/"):
        stream_url = f"{base_url}{stream_url}"

    stream_error: str | None = None
    try:
        audio, sr_stream, enc, http_meta = _capture_from_http_stream(
            probe,
            duration_s=duration_s,
            url_override=str(stream_url),
            timeout_s=max(timeout_s, duration_s + 4.0),
        )
    except Exception as exc:
        stream_error = str(exc)
        # Status-only sdm-ctl without capture ring: return concise silent placeholder tagged with status_only=True
        sr_stream = int(alsa_rate or probe.sample_rate or 48000)
        n_stub = max(64, int(round(min(duration_s, 0.1) * sr_stream)))
        audio = np.zeros((n_stub, max(1, probe.channels)), dtype=np.float64)
        enc = "dop" if dop_active else "pcm"
        http_meta = {"status_only": True, "capture_stream_error": stream_error}

    rate_mismatch = False
    if alsa_rate is not None:
        alsa_r = int(alsa_rate)
        # Account for DoP 16x unpacking: PCM rate 176400 -> DSD64 2822400
        expected_match = (sr_stream == alsa_r) or (enc == "dop" and sr_stream == alsa_r * 16)
        rate_mismatch = not expected_match

    meta: dict[str, Any] = {
        "status_url": status_url,
        "stream_url": str(stream_url),
        "alsa_hw_params": {
            "rate": int(alsa_rate) if alsa_rate is not None else None,
            "format": alsa_format,
            "access": alsa_access,
            "xruns": alsa_xruns,
            "dop_active": dop_active,
            "device": hw_params.get("device"),
            "state": hw_params.get("state") or status_payload.get("state"),
        },
        "alsa_rate_mismatch": rate_mismatch,
        "http_meta": http_meta,
    }
    if stream_error is not None:
        meta["status_only"] = True
        meta["capture_stream_error"] = stream_error
    return audio, int(sr_stream), enc, meta


def generate_sdmp_header_template(language: str = "c") -> dict[str, Any]:
    """Generate a compile-ready 64-byte SDMP v1 lock-free POSIX SHM ring writer template ('c', 'swift', or 'rust')."""
    lang = language.lower().strip()
    if lang == "c":
        filename = "sdm_probe_shm.h"
        code = """/* sdm_probe_shm.h — SDMP v1 Cross-Platform Lock-Free Shared Memory Probe Ring (64-byte header)
 * Compatible with sdm-lab-audio-mcp `dsp_tap_shm` (`shm:///sdm_probe_<name>`).
 * Supports macOS (arm64 & Intel x86_64), Linux (POSIX shm_open), & Windows (CreateFileMappingA).
 * Zero syscalls or allocations in the real-time audio callback!
 */
#ifndef SDM_PROBE_SHM_H
#define SDM_PROBE_SHM_H

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#  define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <stdatomic.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#define SDMP_MAGIC          0x53444D50u /* 'SDMP' little-endian */
#define SDMP_VERSION        1u

typedef enum {
    SDMP_DTYPE_FLOAT32   = 1,
    SDMP_DTYPE_FLOAT64   = 2,
    SDMP_DTYPE_INT32     = 3,
    SDMP_DTYPE_DOP32     = 4,
    SDMP_DTYPE_DSD_U32   = 5,
} sdmp_dtype_t;

#if defined(_MSC_VER)
#  pragma pack(push, 1)
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t dtype_code;
    uint64_t capacity_frames;
    volatile int64_t write_frame_cursor;
    volatile int64_t stream_generation;
    uint8_t  reserved[24];
} sdmp_header_t;
#  pragma pack(pop)
#else
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t dtype_code;
    uint64_t capacity_frames;
#  if defined(_WIN32)
    volatile int64_t write_frame_cursor;
    volatile int64_t stream_generation;
#  else
    _Atomic uint64_t write_frame_cursor;
    _Atomic uint64_t stream_generation;
#  endif
    uint8_t  reserved[24];
} sdmp_header_t;
#endif

#if defined(__cplusplus)
static_assert(sizeof(sdmp_header_t) == 64, "SDMP v1 header must be exactly 64 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(sdmp_header_t) == 64, "SDMP v1 header must be exactly 64 bytes");
#endif

typedef struct {
#if defined(_WIN32)
    HANDLE         map_handle;
#else
    int            fd;
#endif
    size_t         mapped_bytes;
    size_t         frame_bytes;
    sdmp_header_t *hdr;
    uint8_t       *ring;
    char           shm_name[64];
} sdmp_writer_t;

static inline size_t sdmp_sample_bytes(uint16_t dtype_code) {
    return (dtype_code == SDMP_DTYPE_FLOAT64) ? 8u : 4u;
}

static inline int sdmp_writer_open(
    sdmp_writer_t *w,
    const char *name,
    uint32_t sample_rate,
    uint16_t channels,
    uint16_t dtype_code,
    uint64_t capacity_frames
) {
    memset(w, 0, sizeof(*w));
    w->frame_bytes = sdmp_sample_bytes(dtype_code) * (size_t)channels;
    w->mapped_bytes = sizeof(sdmp_header_t) + (size_t)capacity_frames * w->frame_bytes;

#if defined(_WIN32)
    const char *bare = (name[0] == '/') ? name + 1 : name;
    snprintf(w->shm_name, sizeof(w->shm_name), "%s", bare);
    w->map_handle = CreateFileMappingA(
        INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
        (DWORD)((uint64_t)w->mapped_bytes >> 32),
        (DWORD)((uint64_t)w->mapped_bytes & 0xFFFFFFFFu),
        w->shm_name
    );
    if (!w->map_handle) return -1;
    void *ptr = MapViewOfFile(w->map_handle, FILE_MAP_ALL_ACCESS, 0, 0, w->mapped_bytes);
    if (!ptr) { CloseHandle(w->map_handle); w->map_handle = NULL; return -3; }
#else
    snprintf(w->shm_name, sizeof(w->shm_name), "/%s", (name[0] == '/') ? name + 1 : name);
    shm_unlink(w->shm_name);
    w->fd = shm_open(w->shm_name, O_CREAT | O_RDWR, 0666);
    if (w->fd < 0) return -1;
    if (ftruncate(w->fd, (off_t)w->mapped_bytes) != 0) { close(w->fd); return -2; }
    void *ptr = mmap(NULL, w->mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, w->fd, 0);
    if (ptr == MAP_FAILED) { close(w->fd); return -3; }
#endif

    w->hdr  = (sdmp_header_t *)ptr;
    w->ring = (uint8_t *)ptr + sizeof(sdmp_header_t);
    memset(w->hdr, 0, sizeof(sdmp_header_t));
    w->hdr->magic = SDMP_MAGIC;
    w->hdr->version = SDMP_VERSION;
    w->hdr->sample_rate = sample_rate;
    w->hdr->channels = channels;
    w->hdr->dtype_code = dtype_code;
    w->hdr->capacity_frames = capacity_frames;
#if defined(_WIN32)
    InterlockedExchange64(&w->hdr->write_frame_cursor, 0);
    InterlockedExchange64(&w->hdr->stream_generation, 1);
#else
    atomic_store_explicit(&w->hdr->write_frame_cursor, 0u, memory_order_relaxed);
    atomic_store_explicit(&w->hdr->stream_generation, 1u, memory_order_release);
#endif
    return 0;
}

/* Real-time safe lock-free ring write (interleaved frames) */
static inline void sdmp_writer_push_rt(sdmp_writer_t *w, const void *frames, uint64_t n_frames) {
    if (!w->hdr || n_frames == 0) return;
    uint64_t cap = w->hdr->capacity_frames;
#if defined(_WIN32)
    uint64_t cur = (uint64_t)InterlockedCompareExchange64(&w->hdr->write_frame_cursor, 0, 0);
#else
    uint64_t cur = atomic_load_explicit(&w->hdr->write_frame_cursor, memory_order_relaxed);
#endif
    uint64_t idx = cur % cap;
    uint64_t first = (n_frames < (cap - idx)) ? n_frames : (cap - idx);
    const uint8_t *src = (const uint8_t *)frames;

    memcpy(w->ring + idx * w->frame_bytes, src, (size_t)(first * w->frame_bytes));
    uint64_t rem = n_frames - first;
    if (rem > 0) {
        memcpy(w->ring, src + first * w->frame_bytes, (size_t)(rem * w->frame_bytes));
    }
#if defined(_WIN32)
    MemoryBarrier();
    InterlockedExchange64(&w->hdr->write_frame_cursor, (int64_t)(cur + n_frames));
#else
    atomic_store_explicit(&w->hdr->write_frame_cursor, cur + n_frames, memory_order_release);
#endif
}

static inline void sdmp_writer_bump_generation(sdmp_writer_t *w, uint32_t new_sample_rate) {
    if (!w->hdr) return;
    if (new_sample_rate > 0) w->hdr->sample_rate = new_sample_rate;
#if defined(_WIN32)
    InterlockedIncrement64(&w->hdr->stream_generation);
#else
    atomic_fetch_add_explicit(&w->hdr->stream_generation, 1u, memory_order_release);
#endif
}

static inline void sdmp_writer_close(sdmp_writer_t *w, int unlink_shm) {
#if defined(_WIN32)
    (void)unlink_shm;
    if (w->hdr) UnmapViewOfFile(w->hdr);
    if (w->map_handle) CloseHandle(w->map_handle);
    memset(w, 0, sizeof(*w));
#else
    if (w->hdr) munmap(w->hdr, w->mapped_bytes);
    if (w->fd >= 0) close(w->fd);
    if (unlink_shm && w->shm_name[0]) shm_unlink(w->shm_name);
    memset(w, 0, sizeof(*w));
    w->fd = -1;
#endif
}

#endif /* SDM_PROBE_SHM_H */
"""
    elif lang == "swift":
        filename = "SDMProbeShmWriter.swift"
        code = """// SDMProbeShmWriter.swift — SDMP v1 Lock-Free POSIX Shared Memory Probe Writer (64-byte header)
// Compatible with sdm-lab-audio-mcp `dsp_tap_shm` (`shm:///sdm_probe_<name>`).
//
// Note for Apple Silicon (arm64): macOS marks C variadic `shm_open(const char*, int, ...)`
// unavailable in Swift. Expose a 1-line C helper in your bridging header:
//     static inline int sdmp_shm_open(const char *n, int f, mode_t m) { return shm_open(n, f, m); }
// and pass the returned file descriptor to `SDMProbeShmWriter(shmFD:...)`.
import Darwin
import Foundation

public enum SDMPDType: UInt16 {
    case float32 = 1
    case float64 = 2
    case int32 = 3
    case dop32 = 4
    case dsdU32 = 5

    var sampleBytes: Int { self == .float64 ? 8 : 4 }
}

public final class SDMProbeShmWriter {
    public static let magic: UInt32 = 0x53444D50 // 'SDMP'
    public static let version: UInt32 = 1
    public static let headerSize: Int = 64

    private var fd: Int32 = -1
    private var basePtr: UnsafeMutableRawPointer?
    private var mappedBytes: Int = 0
    private let shmName: String
    private let capacityFrames: UInt64
    private let frameBytes: Int
    private var writeCursor: UInt64 = 0
    private var generation: UInt64 = 1

    public init?(shmFD: Int32, name: String, sampleRate: UInt32, channels: UInt16, dtype: SDMPDType, capacityFrames: UInt64 = 131072) {
        self.shmName = name.hasPrefix("/") ? name : "/\\(name)"
        self.capacityFrames = capacityFrames
        self.frameBytes = dtype.sampleBytes * Int(channels)
        self.mappedBytes = Self.headerSize + Int(capacityFrames) * frameBytes

        guard shmFD >= 0 else { return nil }
        guard ftruncate(shmFD, off_t(mappedBytes)) == 0 else { Darwin.close(shmFD); return nil }

        let ptr = mmap(nil, mappedBytes, PROT_READ | PROT_WRITE, MAP_SHARED, shmFD, 0)
        guard ptr != MAP_FAILED, let validPtr = ptr else { Darwin.close(shmFD); return nil }

        self.fd = shmFD
        self.basePtr = validPtr
        memset(validPtr, 0, Self.headerSize)
        validPtr.storeBytes(of: Self.magic.littleEndian, toByteOffset: 0, as: UInt32.self)
        validPtr.storeBytes(of: Self.version.littleEndian, toByteOffset: 4, as: UInt32.self)
        validPtr.storeBytes(of: sampleRate.littleEndian, toByteOffset: 8, as: UInt32.self)
        validPtr.storeBytes(of: channels.littleEndian, toByteOffset: 12, as: UInt16.self)
        validPtr.storeBytes(of: dtype.rawValue.littleEndian, toByteOffset: 14, as: UInt16.self)
        validPtr.storeBytes(of: capacityFrames.littleEndian, toByteOffset: 16, as: UInt64.self)
        validPtr.storeBytes(of: UInt64(0).littleEndian, toByteOffset: 24, as: UInt64.self)
        validPtr.storeBytes(of: generation.littleEndian, toByteOffset: 32, as: UInt64.self)
        OSMemoryBarrier()
    }

    public func pushRT(_ framesPtr: UnsafeRawPointer, frameCount: UInt64) {
        guard let base = basePtr, frameCount > 0 else { return }
        let ring = base.advanced(by: Self.headerSize)
        let idx = writeCursor % capacityFrames
        let first = min(frameCount, capacityFrames - idx)
        memcpy(ring.advanced(by: Int(idx) * frameBytes), framesPtr, Int(first) * frameBytes)
        let rem = frameCount - first
        if rem > 0 {
            memcpy(ring, framesPtr.advanced(by: Int(first) * frameBytes), Int(rem) * frameBytes)
        }
        OSMemoryBarrier()
        writeCursor &+= frameCount
        base.storeBytes(of: writeCursor.littleEndian, toByteOffset: 24, as: UInt64.self)
    }

    public func close(unlink: Bool = true) {
        if let base = basePtr { munmap(base, mappedBytes); basePtr = nil }
        if fd >= 0 { Darwin.close(fd); fd = -1 }
        if unlink { shm_unlink(shmName) }
    }

    deinit { close(unlink: true) }
}
"""
    elif lang == "rust":
        filename = "sdmp_shm.rs"
        code = """// sdmp_shm.rs — SDMP v1 Lock-Free POSIX Shared Memory Probe Header (64 bytes, #[repr(C)])
// Compatible with sdm-lab-audio-mcp `dsp_tap_shm` (`shm:///sdm_probe_<name>`).
use std::sync::atomic::{AtomicU64, Ordering};

pub const SDMP_MAGIC: u32 = 0x5344_4D50; // 'SDMP'
pub const SDMP_VERSION: u32 = 1;

#[repr(u16)]
#[derive(Copy, Clone, Debug)]
pub enum SdmpDType {
    Float32 = 1,
    Float64 = 2,
    Int32 = 3,
    Dop32 = 4,
    DsdU32 = 5,
}

#[repr(C)]
pub struct SdmpHeader {
    pub magic: u32,
    pub version: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub dtype_code: u16,
    pub capacity_frames: u64,
    pub write_frame_cursor: AtomicU64,
    pub stream_generation: AtomicU64,
    pub reserved: [u8; 24],
}

const _: () = assert!(std::mem::size_of::<SdmpHeader>() == 64);

/// Real-time safe lock-free ring push into mapped ring slice following `SdmpHeader`.
pub unsafe fn sdmp_push_rt(hdr: &SdmpHeader, ring: *mut u8, frame_bytes: usize, src: &[u8], n_frames: u64) {
    if n_frames == 0 { return; }
    let cap = hdr.capacity_frames;
    let cur = hdr.write_frame_cursor.load(Ordering::Relaxed);
    let idx = (cur % cap) as usize;
    let first = (n_frames.min(cap - (idx as u64))) as usize;
    let first_bytes = first * frame_bytes;
    std::ptr::copy_nonoverlapping(src.as_ptr(), ring.add(idx * frame_bytes), first_bytes);
    let rem = (n_frames as usize) - first;
    if rem > 0 {
        std::ptr::copy_nonoverlapping(src.as_ptr().add(first_bytes), ring, rem * frame_bytes);
    }
    hdr.write_frame_cursor.store(cur.wrapping_add(n_frames), Ordering::Release);
}
"""
    else:
        raise ValueError(f"Unsupported language '{language}'. Use 'c', 'swift', or 'rust'.")

    return {
        "language": lang,
        "recommended_filename": filename,
        "header_size_bytes": SHM_HEADER_STRUCT.size,
        "magic_hex": f"0x{SHM_MAGIC:08X}",
        "version": SHM_VERSION,
        "dtype_codes": SHM_DTYPE_CODE_TO_NAME,
        "template_code": code,
    }


def _split_device_uid_and_name(device: str | int | None) -> tuple[str | None, str | None]:
    if not isinstance(device, str) or not device.strip():
        return None, None
    s = device.strip()
    if ":" in s or s.startswith("BuiltIn") or "." in s:
        return s, None
    return None, s


def capture_single_probe_with_meta(
    probe: ProbeConfig,
    duration_s: float,
    artifact_dir: Path | None = None,
) -> tuple[np.ndarray, int, str, dict[str, Any]]:
    """Capture audio synchronously from any ProbeConfig -> (samples, sample_rate, encoding, extra_meta)."""
    orig_st = probe.source_type
    st = resolve_effective_source_type(orig_st)

    if st in ("coreaudio_input", "e1da_adc"):
        sd = _import_sounddevice()
        backend_hint = "e1da" if st == "e1da_adc" else "loopback"
        dev_id = resolve_device_id(probe.device, direction="input", backend=backend_hint)
        if probe.sample_rate is not None:
            sr = int(probe.sample_rate)
        else:
            info = sd.query_devices(dev_id)
            sr = int(round(float(info.get("default_samplerate", 48000.0))))
        frames = max(1, int(round(duration_s * sr)))
        rec = sd.rec(
            frames,
            samplerate=sr,
            channels=int(probe.channels),
            dtype=probe.dtype,
            device=dev_id,
            blocking=True,
        )
        return ensure_2d(rec), sr, "pcm", {}

    if st in COREAUDIO_TAP_TYPES:
        mode_map = {
            "coreaudio_process_tap": "process",
            "coreaudio_device_tap": "device",
            "coreaudio_global_tap": "global",
        }
        tmp_wav: Path | None = None
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            tmp_wav = artifact_dir / f"_tap_{probe.probe_id}_{uuid.uuid4().hex[:8]}.wav"
        dev_uid, dev_name = _split_device_uid_and_name(probe.device)
        payload = capture_coreaudio_tap(
            mode=mode_map[st],
            duration_s=duration_s,
            output_wav=tmp_wav,
            pid=probe.process_pid,
            bundle_id=probe.bundle_id,
            device_uid=dev_uid,
            device_name=dev_name,
            stream_index=probe.stream_index,
        )
        wav_path = Path(payload["output_wav"])
        try:
            data, sr_read = sf.read(str(wav_path), dtype="float64", always_2d=True)
        finally:
            if tmp_wav is not None and wav_path.exists():
                wav_path.unlink(missing_ok=True)
        extra = {
            "first_host_time_ns": payload.get("first_host_time_ns", 0),
            "dropped_frames": payload.get("dropped_frames", 0),
            "segments": payload.get("segments", []),
        }
        return ensure_2d(data), int(sr_read), "pcm", extra

    if st in LINUX_TAP_TYPES:
        backend_hint = (
            "auto"
            if orig_st in GENERIC_TAP_TYPES
            else ("pipewire" if st == "pipewire_tap" else ("pulseaudio" if st == "pulseaudio_tap" else "alsa"))
        )
        if orig_st == "process_tap" or (probe.process_pid is not None or probe.bundle_id):
            l_mode = "process"
        elif orig_st == "device_tap" or probe.device is not None:
            l_mode = "device"
        else:
            l_mode = "global"
        tmp_wav_l: Path | None = None
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            tmp_wav_l = artifact_dir / f"_ltap_{probe.probe_id}_{uuid.uuid4().hex[:8]}.wav"
        payload_l = capture_linux_tap(
            mode=l_mode,
            duration_s=duration_s,
            output_wav=tmp_wav_l,
            sample_rate=int(probe.sample_rate or 48000),
            channels=int(probe.channels),
            pid=probe.process_pid,
            bundle_id=probe.bundle_id,
            device=str(probe.device) if probe.device is not None else None,
            backend=backend_hint,
        )
        wav_path_l = Path(payload_l["output_wav"])
        try:
            data_l, sr_l = sf.read(str(wav_path_l), dtype="float64", always_2d=True)
        finally:
            if tmp_wav_l is not None and wav_path_l.exists():
                wav_path_l.unlink(missing_ok=True)
        return ensure_2d(data_l), int(sr_l), "pcm", {"linux_backend": payload_l.get("backend")}

    if st in WINDOWS_TAP_TYPES:
        w_mode = "process" if st == "wasapi_process_tap" else ("device" if probe.device is not None else "global")
        tmp_wav_w: Path | None = None
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            tmp_wav_w = artifact_dir / f"_wtap_{probe.probe_id}_{uuid.uuid4().hex[:8]}.wav"
        dev_uid_w, dev_name_w = _split_device_uid_and_name(probe.device)
        payload_w = capture_windows_tap(
            mode=w_mode,
            duration_s=duration_s,
            output_wav=tmp_wav_w,
            pid=probe.process_pid,
            device_uid=dev_uid_w,
            device_name=dev_name_w,
        )
        wav_path_w = Path(payload_w["output_wav"])
        try:
            data_w, sr_w = sf.read(str(wav_path_w), dtype="float64", always_2d=True)
        finally:
            if tmp_wav_w is not None and wav_path_w.exists():
                wav_path_w.unlink(missing_ok=True)
        return ensure_2d(data_w), int(sr_w), "pcm", {"windows_target": payload_w.get("target_description")}

    if st == "dsp_tap_pipe":
        arr, sr, enc = _capture_from_dsp_pipe(probe, duration_s=duration_s)
        return arr, sr, enc, {}

    if st == "dsp_tap_shm":
        return _capture_from_dsp_shm(probe, duration_s=duration_s)

    if st == "dsp_tap_file":
        arr, sr, enc = _capture_from_dsp_file(probe, duration_s=duration_s)
        return arr, sr, enc, {}

    if st == "http_stream":
        return _capture_from_http_stream(probe, duration_s=duration_s)

    if st == "sdm_ctl_remote":
        return _capture_from_sdm_ctl_remote(probe, duration_s=duration_s)

    raise ValueError(f"Unsupported probe source_type: {orig_st}")


def capture_single_probe(
    probe: ProbeConfig,
    duration_s: float,
    artifact_dir: Path | None = None,
) -> tuple[np.ndarray, int]:
    """Capture audio synchronously from any ProbeConfig source type."""
    arr, sr, _, _ = capture_single_probe_with_meta(
        probe,
        duration_s=duration_s,
        artifact_dir=artifact_dir,
    )
    return arr, sr


class _SingleProbeBackgroundRunner:
    """Runs a continuous background recording for one probe until stop() is called."""

    def __init__(self, probe: ProbeConfig, out_wav: Path, max_duration_s: float = 600.0) -> None:
        self.probe = probe
        self.out_wav = out_wav
        self.max_duration_s = max_duration_s
        self.sample_rate: int = int(probe.sample_rate or 48000)
        self.error: str | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sd_stream: Any = None
        self._sd_chunks: list[np.ndarray] = []
        self._sd_lock = threading.Lock()
        self._tap_recorder: CoreAudioTapRecorder | LinuxTapRecorder | WindowsTapRecorder | None = None
        self._stream_audio: np.ndarray | None = None

    def start(self) -> None:
        orig_st = self.probe.source_type
        st = resolve_effective_source_type(orig_st)
        self.out_wav.parent.mkdir(parents=True, exist_ok=True)

        if st in ("coreaudio_input", "e1da_adc"):
            sd = _import_sounddevice()
            backend_hint = "e1da" if st == "e1da_adc" else "loopback"
            dev_id = resolve_device_id(self.probe.device, direction="input", backend=backend_hint)
            if self.probe.sample_rate is None:
                info = sd.query_devices(dev_id)
                self.sample_rate = int(round(float(info.get("default_samplerate", 48000.0))))
            max_frames = int(round(self.max_duration_s * self.sample_rate))
            captured = [0]

            def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                _ = time_info, status
                with self._sd_lock:
                    if captured[0] < max_frames:
                        self._sd_chunks.append(indata.copy())
                        captured[0] += frames

            self._sd_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=int(self.probe.channels),
                dtype=self.probe.dtype,
                device=dev_id,
                callback=_cb,
            )
            self._sd_stream.start()
            return

        if st in COREAUDIO_TAP_TYPES:
            mode_map = {
                "coreaudio_process_tap": "process",
                "coreaudio_device_tap": "device",
                "coreaudio_global_tap": "global",
            }
            dev_uid, dev_name = _split_device_uid_and_name(self.probe.device)
            self._tap_recorder = CoreAudioTapRecorder(
                mode=mode_map[st],
                output_wav=self.out_wav,
                pid=self.probe.process_pid,
                bundle_id=self.probe.bundle_id,
                device_uid=dev_uid,
                device_name=dev_name,
                stream_index=self.probe.stream_index,
                max_duration_s=self.max_duration_s,
            )
            self._tap_recorder.start()
            return

        if st in LINUX_TAP_TYPES:
            b_hint = (
                "auto"
                if orig_st in GENERIC_TAP_TYPES
                else ("pipewire" if st == "pipewire_tap" else ("pulseaudio" if st == "pulseaudio_tap" else "alsa"))
            )
            l_mode = (
                "process"
                if (orig_st == "process_tap" or self.probe.process_pid is not None or self.probe.bundle_id)
                else ("device" if (orig_st == "device_tap" or self.probe.device is not None) else "global")
            )
            self._tap_recorder = LinuxTapRecorder(
                mode=l_mode,
                output_wav=self.out_wav,
                sample_rate=self.sample_rate,
                channels=int(self.probe.channels),
                pid=self.probe.process_pid,
                bundle_id=self.probe.bundle_id,
                device=str(self.probe.device) if self.probe.device is not None else None,
                backend=b_hint,
                max_duration_s=self.max_duration_s,
            )
            self._tap_recorder.start()
            return

        if st in WINDOWS_TAP_TYPES:
            w_mode = "process" if st == "wasapi_process_tap" else ("device" if self.probe.device is not None else "global")
            dev_uid_w, dev_name_w = _split_device_uid_and_name(self.probe.device)
            self._tap_recorder = WindowsTapRecorder(
                mode=w_mode,
                output_wav=self.out_wav,
                pid=self.probe.process_pid,
                device_uid=dev_uid_w,
                device_name=dev_name_w,
                max_duration_s=self.max_duration_s,
            )
            self._tap_recorder.start()
            return

        if st in ("dsp_tap_pipe", "dsp_tap_shm"):
            def _run_stream() -> None:
                try:
                    if st == "dsp_tap_shm":
                        arr, sr, _, _ = _capture_from_dsp_shm(
                            self.probe,
                            duration_s=self.max_duration_s,
                            stop_event=self._stop_event,
                        )
                    else:
                        arr, sr, _ = _capture_from_dsp_pipe(
                            self.probe,
                            duration_s=self.max_duration_s,
                            stop_event=self._stop_event,
                        )
                    self._stream_audio = arr
                    self.sample_rate = sr
                except Exception as exc:
                    self.error = str(exc)

            self._thread = threading.Thread(
                target=_run_stream,
                name=f"probe-stream-{self.probe.probe_id}",
                daemon=True,
            )
            self._thread.start()
            return

        if st in ("dsp_tap_file", "http_stream", "sdm_ctl_remote"):
            return

        raise ValueError(f"Unsupported source_type for session: {st}")

    def stop(self) -> tuple[np.ndarray, int, str | None]:
        st = resolve_effective_source_type(self.probe.source_type)
        if st in ("coreaudio_input", "e1da_adc"):
            if self._sd_stream is not None:
                try:
                    self._sd_stream.stop()
                    self._sd_stream.close()
                finally:
                    self._sd_stream = None
            with self._sd_lock:
                arr = (
                    ensure_2d(np.concatenate(self._sd_chunks, axis=0))
                    if self._sd_chunks
                    else np.zeros((0, self.probe.channels), dtype=np.float64)
                )
            if arr.shape[0] > 0:
                sf.write(str(self.out_wav), arr.astype(np.float32), self.sample_rate, subtype="FLOAT")
                return arr, self.sample_rate, str(self.out_wav)
            return arr, self.sample_rate, None

        if st in COREAUDIO_TAP_TYPES or st in LINUX_TAP_TYPES or st in WINDOWS_TAP_TYPES:
            if self._tap_recorder is None:
                return np.zeros((0, self.probe.channels), dtype=np.float64), self.sample_rate, None
            payload = self._tap_recorder.stop()
            self.sample_rate = int(round(float(payload.get("sample_rate", self.sample_rate))))
            if self.out_wav.exists():
                arr, sr = sf.read(str(self.out_wav), dtype="float64", always_2d=True)
                return ensure_2d(arr), int(sr), str(self.out_wav)
            return np.zeros((0, self.probe.channels), dtype=np.float64), self.sample_rate, None

        if st in ("dsp_tap_pipe", "dsp_tap_shm"):
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=3.0)
                self._thread = None
            if self.error:
                raise RuntimeError(self.error)
            arr = (
                self._stream_audio
                if self._stream_audio is not None
                else np.zeros((0, self.probe.channels), dtype=np.float64)
            )
            if arr.shape[0] > 0:
                sf.write(str(self.out_wav), arr.astype(np.float32), self.sample_rate, subtype="FLOAT")
                return arr, self.sample_rate, str(self.out_wav)
            return arr, self.sample_rate, None

        if st == "dsp_tap_file":
            arr, sr, _ = _capture_from_dsp_file(self.probe, duration_s=0.0)
            self.sample_rate = sr
            if arr.shape[0] > 0:
                sf.write(str(self.out_wav), arr.astype(np.float32), sr, subtype="FLOAT")
                return arr, sr, str(self.out_wav)
            return arr, sr, None

        if st in ("http_stream", "sdm_ctl_remote"):
            arr, sr, _, _ = capture_single_probe_with_meta(self.probe, duration_s=min(self.max_duration_s, 10.0))
            self.sample_rate = sr
            if arr.shape[0] > 0:
                sf.write(str(self.out_wav), arr.astype(np.float32), sr, subtype="FLOAT")
                return arr, sr, str(self.out_wav)
            return arr, sr, None

        return np.zeros((0, self.probe.channels), dtype=np.float64), self.sample_rate, None


class MultiProbeSession:
    """Simultaneous background recording across multiple attached chain probes + CoreAudioWatcher."""

    def __init__(
        self,
        probes: list[ProbeConfig],
        artifact_dir: Path,
        session_id: str | None = None,
        watch_music_app: bool = True,
        poll_interval_s: float = 0.5,
        max_duration_s: float = 600.0,
    ) -> None:
        self.session_id = session_id or f"mprobe_{uuid.uuid4().hex[:10]}"
        self.probes = sorted(probes, key=lambda p: (p.order, p.probe_id))
        self.artifact_dir = artifact_dir
        self.max_duration_s = max_duration_s
        self._started_at_utc = utc_now_iso()
        self._stopped_at_utc: str | None = None
        self._t0 = 0.0
        self._active = False
        self._runners: dict[str, _SingleProbeBackgroundRunner] = {}
        self.probe_wavs: dict[str, str] = {}
        self.watcher = CoreAudioWatcher(
            device_spec=None,
            poll_interval_s=poll_interval_s,
            watch_music_app=watch_music_app,
        )

    def start(self) -> tuple[SessionInfo, dict[str, str]]:
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self._t0 = time.monotonic()
        self._started_at_utc = utc_now_iso()
        errors: dict[str, str] = {}

        for p in self.probes:
            wav_path = self.artifact_dir / f"{self.session_id}_{p.probe_id}.wav"
            runner = _SingleProbeBackgroundRunner(p, wav_path, max_duration_s=self.max_duration_s)
            try:
                runner.start()
                self._runners[p.probe_id] = runner
            except Exception as exc:
                errors[p.probe_id] = str(exc)

        if not self._runners:
            raise RuntimeError(f"All probes failed to start: {errors}")

        self._active = True
        self.watcher.start(t0_monotonic=self._t0)
        return self.info(), errors

    def stop(
        self,
    ) -> tuple[SessionInfo, dict[str, tuple[np.ndarray, int, str | None]], dict[str, str], list[CoreAudioEvent]]:
        self._active = False
        self._stopped_at_utc = utc_now_iso()
        events = self.watcher.stop()

        results: dict[str, tuple[np.ndarray, int, str | None]] = {}
        errors: dict[str, str] = {}
        for pid, runner in self._runners.items():
            try:
                arr, sr, wav_str = runner.stop()
                results[pid] = (arr, sr, wav_str)
                if wav_str:
                    self.probe_wavs[pid] = wav_str
            except Exception as exc:
                errors[pid] = str(exc)

        return self.info(), results, errors, events

    def info(self) -> SessionInfo:
        elapsed = max(0.0, time.monotonic() - self._t0) if self._t0 > 0 else 0.0
        primary_sr = next(
            (p.sample_rate for p in self.probes if p.sample_rate is not None),
            48000,
        )
        return SessionInfo(
            session_id=self.session_id,
            active=self._active,
            profile="multi_probe",
            backend="multi_probe",
            source_mode="music_app_live",
            sample_rate=int(primary_sr),
            channels=2,
            started_at_utc=self._started_at_utc,
            stopped_at_utc=self._stopped_at_utc,
            elapsed_s=round(elapsed, 3),
            captured_frames=0,
            events_count=len(self.watcher.events),
            probe_ids=[p.probe_id for p in self.probes],
        )


class ProbeRegistry:
    """Registry of named measurement probes ordered along the audio signal chain."""

    def __init__(self) -> None:
        self._probes: dict[str, ProbeConfig] = {}
        self.last_captures: dict[str, dict[str, Any]] = {}
        self.active_multi_session: MultiProbeSession | None = None

    def attach(self, probe: ProbeConfig) -> ProbeConfig:
        self._probes[probe.probe_id] = probe.model_copy(deep=True)
        return self._probes[probe.probe_id]

    def detach(self, probe_id: str) -> bool:
        return self._probes.pop(probe_id, None) is not None

    def configure_chain(
        self,
        probes: list[ProbeConfig],
        replace_all: bool = True,
    ) -> list[ProbeConfig]:
        """Atomically attach a batch of probes (optionally clearing existing topology first)."""
        if replace_all:
            self._probes.clear()
        for p in probes:
            self.attach(p)
        return self.list_ordered(enabled_only=False)

    def get(self, probe_id: str) -> ProbeConfig:
        if probe_id not in self._probes:
            raise KeyError(
                f"Probe '{probe_id}' is not attached. Attached probes: {list(self._probes.keys())}"
            )
        return self._probes[probe_id]

    def list_ordered(self, probe_ids: list[str] | None = None, enabled_only: bool = True) -> list[ProbeConfig]:
        if probe_ids is not None:
            selected = [self.get(pid) for pid in probe_ids]
        else:
            selected = [p for p in self._probes.values() if (p.enabled or not enabled_only)]
        return sorted(selected, key=lambda p: (p.order, p.probe_id))

    def capture_concurrent(
        self,
        probe_ids: list[str] | None,
        duration_s: float,
        artifact_dir: Path,
    ) -> dict[str, dict[str, Any]]:
        """Capture from one or multiple probes simultaneously.

        When >= 2 macOS CoreAudio taps are requested, batches them into ONE native
        `capture-multi` process aligned by hardware `mHostTime` (< 1 sample jitter).
        """
        targets = self.list_ordered(probe_ids=probe_ids, enabled_only=True)
        if not targets:
            raise ValueError("No enabled probes attached. Use attach_probe first.")

        ca_taps = [p for p in targets if resolve_effective_source_type(p.source_type) in COREAUDIO_TAP_TYPES]
        other_probes = [p for p in targets if resolve_effective_source_type(p.source_type) not in COREAUDIO_TAP_TYPES]
        use_multi_tap = len(ca_taps) >= 2
        individual_probes = other_probes if use_multi_tap else targets

        num_workers = len(individual_probes) + (1 if use_multi_tap else 0)
        barrier = threading.Barrier(max(1, num_workers))
        out: dict[str, dict[str, Any]] = {}

        def _single_worker(p: ProbeConfig) -> dict[str, dict[str, Any]]:
            try:
                barrier.wait(timeout=5.0)
            except threading.BrokenBarrierError:
                pass
            try:
                audio, sr, enc, meta = capture_single_probe_with_meta(
                    p,
                    duration_s=duration_s,
                    artifact_dir=artifact_dir,
                )
                return {
                    p.probe_id: {
                        "ok": True,
                        "probe": p,
                        "audio": audio,
                        "sample_rate": sr,
                        "detected_encoding": enc,
                        "meta": meta,
                        "error": None,
                    }
                }
            except Exception as exc:
                return {
                    p.probe_id: {
                        "ok": False,
                        "probe": p,
                        "audio": None,
                        "sample_rate": p.sample_rate or 0,
                        "detected_encoding": "pcm",
                        "meta": {},
                        "error": str(exc),
                    }
                }

        def _multi_tap_worker(tap_probes: list[ProbeConfig]) -> dict[str, dict[str, Any]]:
            try:
                barrier.wait(timeout=5.0)
            except threading.BrokenBarrierError:
                pass
            artifact_dir.mkdir(parents=True, exist_ok=True)
            mode_map = {
                "coreaudio_process_tap": "process",
                "coreaudio_device_tap": "device",
                "coreaudio_global_tap": "global",
            }
            tmp_paths: dict[str, Path] = {}
            spec_items: list[dict[str, Any]] = []
            by_id = {p.probe_id: p for p in tap_probes}
            for p in tap_probes:
                tmp_w = artifact_dir / f"_mtap_{p.probe_id}_{uuid.uuid4().hex[:8]}.wav"
                tmp_paths[p.probe_id] = tmp_w
                dev_uid, dev_name = _split_device_uid_and_name(p.device)
                spec_items.append(
                    {
                        "probe_id": p.probe_id,
                        "mode": mode_map[resolve_effective_source_type(p.source_type)],
                        "pid": p.process_pid,
                        "bundle_id": p.bundle_id,
                        "device_uid": dev_uid,
                        "device_name": dev_name,
                        "stream_index": p.stream_index,
                        "duration_s": duration_s,
                        "output_wav": str(tmp_w),
                    }
                )
            batch_out: dict[str, dict[str, Any]] = {}
            try:
                multi_payload = capture_coreaudio_taps_multi(spec_items)
                for item in multi_payload.get("results", []):
                    pid = item["probe_id"]
                    pl = item["payload"]
                    p = by_id[pid]
                    if pl.get("status") != "ok":
                        batch_out[pid] = {
                            "ok": False,
                            "probe": p,
                            "audio": None,
                            "sample_rate": 0,
                            "detected_encoding": "pcm",
                            "meta": {},
                            "error": pl.get("error") or "capture-multi tap error",
                        }
                        continue
                    wpath = Path(pl["output_wav"])
                    data, sr_r = sf.read(str(wpath), dtype="float64", always_2d=True)
                    batch_out[pid] = {
                        "ok": True,
                        "probe": p,
                        "audio": ensure_2d(data),
                        "sample_rate": int(sr_r),
                        "detected_encoding": "pcm",
                        "meta": {
                            "first_host_time_ns": pl.get("first_host_time_ns", 0),
                            "trimmed_leading_frames": pl.get("trimmed_leading_frames", 0),
                            "dropped_frames": pl.get("dropped_frames", 0),
                            "segments": pl.get("segments", []),
                        },
                        "error": None,
                    }
            except Exception as exc:
                for p in tap_probes:
                    batch_out[p.probe_id] = {
                        "ok": False,
                        "probe": p,
                        "audio": None,
                        "sample_rate": 0,
                        "detected_encoding": "pcm",
                        "meta": {},
                        "error": str(exc),
                    }
            finally:
                for tmp_w in tmp_paths.values():
                    tmp_w.unlink(missing_ok=True)
            return batch_out

        with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
            futs = [pool.submit(_single_worker, p) for p in individual_probes]
            if use_multi_tap:
                futs.append(pool.submit(_multi_tap_worker, ca_taps))
            for fut in as_completed(futs):
                out.update(fut.result())

        return {p.probe_id: out[p.probe_id] for p in targets if p.probe_id in out}
