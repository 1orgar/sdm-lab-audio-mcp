"""Unified audio capture abstraction (Loopback / E1DA), artifact storage, and live sessions."""

from __future__ import annotations

import json
import threading
import time
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from sdm_lab_audio_mcp.audio.coreaudio_watch import CoreAudioWatcher
from sdm_lab_audio_mcp.audio.devices import (
    _import_sounddevice,
    check_format_support,
    resolve_device_id,
)
from sdm_lab_audio_mcp.audio.dsd import (
    audit_dop_int32_container,
    detect_and_unpack_dop_int32,
    read_dff,
    read_dsf,
    unpack_dop_int32_forced,
)
from sdm_lab_audio_mcp.audio.probes import ProbeRegistry
from sdm_lab_audio_mcp.dsp.windowing import ensure_2d
from sdm_lab_audio_mcp.models import (
    ArtifactBundle,
    CoreAudioEvent,
    ProbeConfig,
    ProfileConfig,
    SessionInfo,
    utc_now_iso,
)


def default_profiles_path() -> Path:
    """Locate config/profiles.example.json relative to the repository root if available."""
    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "config" / "profiles.json",
        Path.cwd() / "config" / "profiles.example.json",
        here.parents[3] / "config" / "profiles.example.json",
        here.parents[1] / "_bundled" / "profiles.example.json",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def save_artifacts(
    samples: np.ndarray,
    sample_rate: int,
    artifact_dir: Path,
    prefix: str,
    metadata: dict[str, Any] | None = None,
    save_npy: bool = False,
) -> ArtifactBundle:
    """Persist audio capture as WAV (float32), compact JSON metadata, and optional NPY."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
    stem = f"{prefix}_{stamp}"

    arr = ensure_2d(samples)
    wav_path = artifact_dir / f"{stem}.wav"
    sf.write(str(wav_path), arr.astype(np.float32), int(sample_rate), subtype="FLOAT")

    npy_path_str: str | None = None
    if save_npy:
        npy_path = artifact_dir / f"{stem}.npy"
        np.save(str(npy_path), arr)
        npy_path_str = str(npy_path)

    json_path_str: str | None = None
    if metadata is not None:
        json_path = artifact_dir / f"{stem}.json"
        json_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        json_path_str = str(json_path)

    return ArtifactBundle(
        wav_path=str(wav_path),
        npy_path=npy_path_str,
        json_path=json_path_str,
    )


def load_audio_file_with_meta(path: str | Path) -> tuple[np.ndarray, int, str]:
    """Load an audio artifact (.wav/.flac/.aiff with DoP auto-unpack, .dsf, .dff) -> (data, sr, encoding)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio artifact not found: {p}")
    ext = p.suffix.lower()
    if ext == ".npy":
        raise ValueError(
            "Loading raw .npy without sample_rate is unsupported here; pass a .wav/.dsf/.dff artifact."
        )
    if ext == ".dsf":
        data, sr = read_dsf(p)
        return ensure_2d(data), int(sr), "dsf"
    if ext == ".dff":
        data, sr = read_dff(p)
        return ensure_2d(data), int(sr), "dff"

    info = sf.info(str(p))
    # Auto-detect DoP (0x05/0xFA) on 24-bit and 32-bit integer PCM containers
    if info.subtype in ("PCM_24", "PCM_32"):
        raw_i32, sr_pcm = sf.read(str(p), dtype="int32", always_2d=True)
        samples, eff_sr, is_dop = detect_and_unpack_dop_int32(raw_i32, int(sr_pcm))
        if is_dop:
            return ensure_2d(samples), int(eff_sr), "dop"

    data, sr = sf.read(str(p), dtype="float64", always_2d=True)
    return ensure_2d(data), int(sr), "pcm"


def load_audio_for_glitch_audit(
    path: str | Path,
) -> tuple[np.ndarray, int, str, np.ndarray | None, int | None]:
    """Load audio for glitch/DoP auditing -> (samples, sr, encoding, dop_raw_int32, dop_pcm_sr).

    Preserves raw int32 frames for PCM_24/PCM_32 DoP containers even when >0.5% markers are corrupted
    so `detect_glitches` can report exact marker/zero-word corruptions alongside demodulated clicks.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio artifact not found: {p}")
    ext = p.suffix.lower()
    if ext in (".wav", ".flac", ".aiff", ".aif"):
        info = sf.info(str(p))
        if info.subtype in ("PCM_24", "PCM_32"):
            raw_i32, sr_pcm = sf.read(str(p), dtype="int32", always_2d=True)
            audit = audit_dop_int32_container(raw_i32, int(sr_pcm), min_dop_ratio=0.80)
            if audit.get("is_dop"):
                samples, eff_sr = unpack_dop_int32_forced(
                    raw_i32,
                    int(sr_pcm),
                    left_justified=bool(audit.get("left_justified", True)),
                )
                return ensure_2d(samples), eff_sr, "dop", raw_i32, int(sr_pcm)
            return ensure_2d(raw_i32.astype(np.float64) / float(2**31)), int(sr_pcm), "pcm", None, None

    data, sr, enc = load_audio_file_with_meta(p)
    return data, sr, enc, None, None


def load_audio_file(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an audio artifact (.wav, .flac, .aiff, .dsf, .dff; auto-unpacks DoP) as float64 (n_samples, ch)."""
    data, sr, _ = load_audio_file_with_meta(path)
    return data, sr


class CaptureBackend(ABC):
    """Abstract capture backend shared between Loopback (BlackHole) and E1DA Cosmos ADC."""

    def __init__(self, profile: ProfileConfig) -> None:
        self.profile = profile

    @abstractmethod
    def capture(self, duration_s: float) -> tuple[np.ndarray, int]:
        """Record a synchronous audio buffer of `duration_s` seconds."""

    @abstractmethod
    def play_and_capture(
        self,
        stimulus: np.ndarray,
        sample_rate: int | None = None,
        settle_s: float = 0.15,
    ) -> tuple[np.ndarray, int]:
        """Play stimulus (if supported) while capturing, trimming settle prefix."""

    def check_ready(self) -> dict[str, Any]:
        """Verify input (and optional output) device resolution and sample-rate support."""
        try:
            in_id = resolve_device_id(
                self.profile.input_device,
                direction="input",
                backend=self.profile.backend,
            )
            ok_in, err_in = check_format_support(
                in_id,
                sample_rate=self.profile.sample_rate,
                channels=self.profile.channels,
                direction="input",
                dtype=self.profile.dtype,
            )
        except Exception as exc:
            return {
                "ready": False,
                "input_device_id": None,
                "input_ok": False,
                "input_error": str(exc),
                "output_device_id": None,
                "output_ok": None,
            }

        out_id: int | None = None
        ok_out: bool | None = None
        err_out: str | None = None
        if self.profile.output_device is not None:
            try:
                out_id = resolve_device_id(
                    self.profile.output_device,
                    direction="output",
                    backend=self.profile.backend,
                )
                ok_out, err_out = check_format_support(
                    out_id,
                    sample_rate=self.profile.sample_rate,
                    channels=self.profile.channels,
                    direction="output",
                    dtype=self.profile.dtype,
                )
            except Exception as exc:
                ok_out = False
                err_out = str(exc)

        return {
            "ready": bool(ok_in and (ok_out is None or ok_out)),
            "input_device_id": in_id,
            "input_ok": ok_in,
            "input_error": err_in,
            "output_device_id": out_id,
            "output_ok": ok_out,
            "output_error": err_out,
        }


class LoopbackCaptureBackend(CaptureBackend):
    """Software-in-the-Loop capture via BlackHole 2ch or virtual CoreAudio loopback."""

    def capture(self, duration_s: float) -> tuple[np.ndarray, int]:
        sd = _import_sounddevice()
        sr = int(self.profile.sample_rate)
        ch = int(self.profile.channels)
        frames = int(round(duration_s * sr))
        in_id = resolve_device_id(self.profile.input_device, direction="input", backend="loopback")
        rec = sd.rec(
            frames,
            samplerate=sr,
            channels=ch,
            dtype=self.profile.dtype,
            device=in_id,
            blocking=True,
        )
        return ensure_2d(rec), sr

    def play_and_capture(
        self,
        stimulus: np.ndarray,
        sample_rate: int | None = None,
        settle_s: float = 0.15,
    ) -> tuple[np.ndarray, int]:
        sd = _import_sounddevice()
        sr = int(sample_rate or self.profile.sample_rate)
        ch = int(self.profile.channels)
        stim = ensure_2d(stimulus)
        if stim.shape[1] != ch:
            if stim.shape[1] == 1:
                stim = np.tile(stim, (1, ch))
            else:
                stim = stim[:, :ch]

        in_id = resolve_device_id(self.profile.input_device, direction="input", backend="loopback")
        out_spec = (
            self.profile.output_device
            if self.profile.output_device is not None
            else self.profile.input_device
        )
        out_id = resolve_device_id(out_spec, direction="output", backend="loopback")

        pad_n = int(round(settle_s * sr))
        padded = np.vstack([stim[:pad_n] if pad_n < stim.shape[0] else stim, stim])
        rec = sd.playrec(
            padded.astype(self.profile.dtype),
            samplerate=sr,
            channels=ch,
            dtype=self.profile.dtype,
            device=(in_id, out_id),
            blocking=True,
        )
        arr = ensure_2d(rec)
        if pad_n > 0 and arr.shape[0] > pad_n + 64:
            arr = arr[pad_n:]
        return arr, sr


class E1DACaptureBackend(CaptureBackend):
    """Hardware-in-the-Loop capture via E1DA Cosmos ADC / ADCiso / ADC DM."""

    def capture(self, duration_s: float) -> tuple[np.ndarray, int]:
        sd = _import_sounddevice()
        sr = int(self.profile.sample_rate)
        ch = int(self.profile.channels)
        frames = int(round(duration_s * sr))
        in_id = resolve_device_id(self.profile.input_device, direction="input", backend="e1da")
        rec = sd.rec(
            frames,
            samplerate=sr,
            channels=ch,
            dtype=self.profile.dtype,
            device=in_id,
            blocking=True,
        )
        return ensure_2d(rec), sr

    def play_and_capture(
        self,
        stimulus: np.ndarray,
        sample_rate: int | None = None,
        settle_s: float = 0.25,
    ) -> tuple[np.ndarray, int]:
        """Play to configured DAC output (if provided) and record from E1DA ADC, or capture externally driven signal."""
        sr = int(sample_rate or self.profile.sample_rate)
        if self.profile.output_device is None:
            # External playback chain (e.g. Music.app -> amr -> DAC -> E1DA ADC)
            dur = ensure_2d(stimulus).shape[0] / float(sr)
            return self.capture(dur)

        sd = _import_sounddevice()
        ch = int(self.profile.channels)
        stim = ensure_2d(stimulus)
        if stim.shape[1] != ch:
            stim = np.tile(stim[:, :1], (1, ch))
        in_id = resolve_device_id(self.profile.input_device, direction="input", backend="e1da")
        out_id = resolve_device_id(self.profile.output_device, direction="output", backend="e1da")

        pad_n = int(round(settle_s * sr))
        padded = np.vstack([stim[:pad_n] if pad_n < stim.shape[0] else stim, stim])
        rec = sd.playrec(
            padded.astype(self.profile.dtype),
            samplerate=sr,
            channels=ch,
            dtype=self.profile.dtype,
            device=(in_id, out_id),
            blocking=True,
        )
        arr = ensure_2d(rec)
        if pad_n > 0 and arr.shape[0] > pad_n + 64:
            arr = arr[pad_n:]
        return arr, sr


def build_backend(profile: ProfileConfig) -> CaptureBackend:
    if profile.backend == "e1da":
        return E1DACaptureBackend(profile)
    return LoopbackCaptureBackend(profile)


class CaptureSession:
    """Continuous background audio capture + CoreAudio/Music.app event watcher."""

    def __init__(
        self,
        profile: ProfileConfig,
        artifact_dir: Path,
        session_id: str | None = None,
        watch_music_app: bool = True,
        poll_interval_s: float = 0.5,
        max_duration_s: float = 600.0,
    ) -> None:
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self.profile = profile
        self.artifact_dir = artifact_dir
        self.max_duration_s = float(max_duration_s)

        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._captured_frames = 0
        self._stream: Any = None
        self._active = False
        self._started_at_utc = utc_now_iso()
        self._stopped_at_utc: str | None = None
        self._t0 = 0.0
        self._elapsed_s = 0.0
        self._overflow_count = 0

        self.wav_path: str | None = None
        self.events_json_path: str | None = None
        self.watcher = CoreAudioWatcher(
            device_spec=profile.input_device,
            poll_interval_s=poll_interval_s,
            watch_music_app=watch_music_app,
        )

    def start(self) -> SessionInfo:
        sd = _import_sounddevice()
        in_id = resolve_device_id(
            self.profile.input_device,
            direction="input",
            backend=self.profile.backend,
        )
        sr = int(self.profile.sample_rate)
        ch = int(self.profile.channels)
        max_frames = int(round(self.max_duration_s * sr))

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            _ = time_info
            with self._lock:
                if status:
                    self._overflow_count += 1
                if self._captured_frames < max_frames:
                    self._chunks.append(indata.copy())
                    self._captured_frames += frames

        self._t0 = time.monotonic()
        self._started_at_utc = utc_now_iso()
        self._stream = sd.InputStream(
            samplerate=sr,
            channels=ch,
            dtype=self.profile.dtype,
            device=in_id,
            callback=_callback,
        )
        self._stream.start()
        self._active = True
        self.watcher.start(t0_monotonic=self._t0)
        return self.info()

    def stop(self) -> tuple[SessionInfo, np.ndarray, list[CoreAudioEvent]]:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._active = False
        self._stopped_at_utc = utc_now_iso()
        self._elapsed_s = max(0.0, time.monotonic() - self._t0) if self._t0 > 0 else 0.0
        events = self.watcher.stop()

        with self._lock:
            if self._chunks:
                audio = ensure_2d(np.concatenate(self._chunks, axis=0))
            else:
                audio = np.zeros((0, self.profile.channels), dtype=np.float64)

        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        wav_file = self.artifact_dir / f"{self.session_id}.wav"
        if audio.shape[0] > 0:
            sf.write(
                str(wav_file),
                audio.astype(np.float32),
                int(self.profile.sample_rate),
                subtype="FLOAT",
            )
            self.wav_path = str(wav_file)

        events_file = self.artifact_dir / f"{self.session_id}_events.json"
        events_payload = {
            "session_id": self.session_id,
            "profile": self.profile.name,
            "backend": self.profile.backend,
            "source_mode": self.profile.source_mode,
            "sample_rate": self.profile.sample_rate,
            "channels": self.profile.channels,
            "started_at_utc": self._started_at_utc,
            "stopped_at_utc": self._stopped_at_utc,
            "overflow_count": self._overflow_count,
            "events": [e.model_dump() for e in events],
        }
        events_file.write_text(json.dumps(events_payload, indent=2), encoding="utf-8")
        self.events_json_path = str(events_file)
        return self.info(), audio, events

    def info(self) -> SessionInfo:
        elapsed = (
            max(0.0, time.monotonic() - self._t0)
            if self._active and self._t0 > 0
            else self._elapsed_s
        )
        with self._lock:
            frames = self._captured_frames
        return SessionInfo(
            session_id=self.session_id,
            active=self._active,
            profile=self.profile.name,
            backend=self.profile.backend,
            source_mode=self.profile.source_mode,
            sample_rate=self.profile.sample_rate,
            channels=self.profile.channels,
            started_at_utc=self._started_at_utc,
            stopped_at_utc=self._stopped_at_utc,
            elapsed_s=round(elapsed, 3),
            captured_frames=frames,
            events_count=len(self.watcher.events),
            wav_path=self.wav_path,
            events_json_path=self.events_json_path,
        )


class LabState:
    """Shared runtime state across MCP tools (active profile, probe registry, sessions, artifacts)."""

    def __init__(
        self,
        profiles_path: Path | None = None,
        artifact_dir: Path | None = None,
    ) -> None:
        self.profiles: dict[str, ProfileConfig] = {}
        self.probes: ProbeRegistry = ProbeRegistry()
        self._explicit_artifact_dir = artifact_dir is not None
        self.artifact_dir: Path = (
            artifact_dir.expanduser().resolve()
            if artifact_dir is not None
            else (Path.cwd() / "artifacts")
        )
        self.active_profile: ProfileConfig = ProfileConfig(name="loopback_48k")
        self.last_artifact_wav: str | None = None
        self.active_session: CaptureSession | None = None
        self.completed_sessions: dict[str, SessionInfo] = {}

        self._load_profiles(profiles_path or default_profiles_path())

    def _load_profiles(self, path: Path) -> None:
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not self._explicit_artifact_dir and raw.get("artifact_dir"):
                self.artifact_dir = Path(raw["artifact_dir"]).expanduser().resolve()
            for name, cfg in raw.get("profiles", {}).items():
                data = dict(cfg)
                data.setdefault("name", name)
                self.profiles[name] = ProfileConfig.model_validate(data)
            for pid, pcfg in raw.get("probes", {}).items():
                pdata = dict(pcfg)
                pdata.setdefault("probe_id", pid)
                self.probes.attach(ProbeConfig.model_validate(pdata))
            default_name = raw.get("default_profile")
            if default_name and default_name in self.profiles:
                self.active_profile = self.profiles[default_name].model_copy(deep=True)
            elif self.profiles:
                first_key = next(iter(self.profiles))
                self.active_profile = self.profiles[first_key].model_copy(deep=True)
        else:
            self.profiles[self.active_profile.name] = self.active_profile.model_copy(deep=True)

    def get_backend(self) -> CaptureBackend:
        return build_backend(self.active_profile)
