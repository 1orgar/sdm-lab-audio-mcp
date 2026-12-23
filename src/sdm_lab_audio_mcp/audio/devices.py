"""CoreAudio / sounddevice device discovery, capability checks, and backend matching."""

from __future__ import annotations

import json
import platform
import subprocess
from typing import Any

from sdm_lab_audio_mcp.models import AudioDeviceInfo

LOOPBACK_PATTERNS = (
    "blackhole",
    "loopback",
    "soundflower",
    "vb-cable",
    "cable output",
    "voicemeeter",
    "virtual",
    "stereo mix",
    "monitor",
    "aloop",
    "pipewire",
)
E1DA_PATTERNS = ("cosmos adc", "e1da", "adciso", "adc dm", "cosmos")


def _hostapi_priority(hostapi_name: str) -> int:
    """Rank PortAudio Host APIs so high-resolution low-latency APIs win over legacy MME/DirectSound."""
    h = hostapi_name.lower()
    if "core audio" in h:
        return 0
    if "asio" in h:
        return 1
    if "wasapi" in h:
        return 2
    if "wdm-ks" in h or "wdm" in h:
        return 3
    if "jack" in h:
        return 1
    if "pipewire" in h:
        return 2
    if "alsa" in h:
        return 3
    if "pulse" in h:
        return 4
    if "directsound" in h:
        return 5
    if "mme" in h:
        return 6
    return 10


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd

        return sd
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            f"sounddevice / PortAudio unavailable: {exc}. "
            "Install PortAudio or verify macOS CoreAudio permissions."
        ) from exc


def _matches_any(name: str, patterns: tuple[str, ...]) -> bool:
    low = name.lower()
    return any(p in low for p in patterns)


def list_audio_devices() -> list[AudioDeviceInfo]:
    """Enumerate all PortAudio / CoreAudio input and output devices."""
    sd = _import_sounddevice()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    result: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        ha_idx = int(dev.get("hostapi", 0))
        ha_name = hostapis[ha_idx]["name"] if 0 <= ha_idx < len(hostapis) else "unknown"
        name = str(dev.get("name", f"device_{idx}"))
        result.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                hostapi=str(ha_name),
                max_input_channels=int(dev.get("max_input_channels", 0)),
                max_output_channels=int(dev.get("max_output_channels", 0)),
                default_samplerate=float(dev.get("default_samplerate", 0.0)),
                is_loopback_candidate=_matches_any(name, LOOPBACK_PATTERNS),
                is_e1da_candidate=_matches_any(name, E1DA_PATTERNS),
            )
        )
    return result


def resolve_device_id(
    device_spec: str | int | None,
    direction: str = "input",
    backend: str = "loopback",
) -> int:
    """Resolve a device name/substring or index to a PortAudio device ID."""
    devices = list_audio_devices()
    is_in = direction == "input"

    def _supports_dir(d: AudioDeviceInfo) -> bool:
        return d.max_input_channels > 0 if is_in else d.max_output_channels > 0

    if isinstance(device_spec, int):
        for d in devices:
            if d.index == device_spec and _supports_dir(d):
                return d.index
        raise ValueError(f"Audio device index {device_spec} not found or lacks {direction} channels")

    if isinstance(device_spec, str) and device_spec.strip():
        needle = device_spec.strip().lower()
        # Sort by preferred low-latency Host API (WASAPI/ASIO > MME on Windows; ALSA/PipeWire on Linux)
        ranked = sorted(
            (d for d in devices if _supports_dir(d)),
            key=lambda d: (_hostapi_priority(d.hostapi), d.index),
        )
        # Exact match first
        for d in ranked:
            if d.name.lower() == needle:
                return d.index
        # Substring match second
        for d in ranked:
            if needle in d.name.lower():
                return d.index
        raise ValueError(
            f"No {direction} audio device matching '{device_spec}'. "
            f"Available: {[f'{d.name} ({d.hostapi})' for d in ranked]}"
        )

    # Auto-detect by backend hint with Host API priority
    ranked = sorted(
        (d for d in devices if _supports_dir(d)),
        key=lambda d: (_hostapi_priority(d.hostapi), d.index),
    )
    for d in ranked:
        if backend == "e1da" and d.is_e1da_candidate:
            return d.index
        if backend == "loopback" and d.is_loopback_candidate:
            return d.index

    raise ValueError(
        f"Could not auto-detect a {backend} {direction} device. "
        "Specify input_device/output_device explicitly via set_profile."
    )


def check_format_support(
    device_id: int,
    sample_rate: int,
    channels: int = 2,
    direction: str = "input",
    dtype: str = "float32",
) -> tuple[bool, str | None]:
    """Verify whether CoreAudio/PortAudio accepts the requested sample rate & channels."""
    sd = _import_sounddevice()
    try:
        if direction == "input":
            sd.check_input_settings(
                device=device_id,
                channels=channels,
                samplerate=float(sample_rate),
                dtype=dtype,
            )
        else:
            sd.check_output_settings(
                device=device_id,
                channels=channels,
                samplerate=float(sample_rate),
                dtype=dtype,
            )
        return True, None
    except Exception as exc:
        return False, str(exc)


def query_device_nominal_sr(device_spec: str | int | None, direction: str = "input") -> float | None:
    """Query the current default/nominal sample rate of a device via sounddevice."""
    try:
        sd = _import_sounddevice()
        if device_spec is None:
            dev_id = sd.default.device[0 if direction == "input" else 1]
        elif isinstance(device_spec, int):
            dev_id = device_spec
        else:
            dev_id = resolve_device_id(device_spec, direction=direction)
        info = sd.query_devices(dev_id)
        return float(info.get("default_samplerate", 0.0)) or None
    except Exception:
        return None


def query_macos_coreaudio_summary(timeout_s: float = 2.0) -> list[dict[str, Any]]:
    """Optional macOS CoreAudio metadata snapshot via system_profiler (best-effort)."""
    if platform.system() != "Darwin":
        return []
    try:
        proc = subprocess.run(
            ["system_profiler", "SPAudioDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        payload = json.loads(proc.stdout)
        items: list[dict[str, Any]] = []
        for group in payload.get("SPAudioDataType", []):
            for dev in group.get("_items", []):
                items.append(
                    {
                        "name": dev.get("_name"),
                        "manufacturer": dev.get("coreaudio_device_manufacturer"),
                        "sample_rate": dev.get("coreaudio_device_srate"),
                        "input_channels": dev.get("coreaudio_device_input"),
                        "output_channels": dev.get("coreaudio_device_output"),
                        "transport": dev.get("coreaudio_device_transport"),
                    }
                )
        return items
    except Exception:
        return []
