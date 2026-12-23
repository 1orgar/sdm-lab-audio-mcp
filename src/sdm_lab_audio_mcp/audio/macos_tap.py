"""Python bridge to the native macOS 14.2+ CoreAudio Process/Device Tap CLI helper."""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from sdm_lab_audio_mcp.models import CoreAudioDeviceDetail, CoreAudioProcessInfo


def _locate_swift_source() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "native" / "macos_coreaudio_tap.swift",
        here.parents[1] / "_bundled" / "macos_coreaudio_tap.swift",
        Path.cwd() / "native" / "macos_coreaudio_tap.swift",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def ensure_tap_helper_binary(force_rebuild: bool = False) -> Path:
    """Ensure the native Swift CoreAudio Tap helper binary is available for host arch (arm64 or Intel x86_64)."""
    if platform.system() != "Darwin":
        raise RuntimeError("CoreAudio Process/Device Tap is only supported on macOS (arm64 & Intel x86_64).")

    env_bin = os.environ.get("SDM_LAB_TAP_HELPER_BIN")
    if env_bin and not force_rebuild:
        p_env = Path(env_bin).expanduser()
        if p_env.exists():
            return p_env

    src = _locate_swift_source()
    if not src.exists():
        raise FileNotFoundError(f"Native CoreAudio tap helper source not found: {src}")

    if src.parent.name == "_bundled":
        build_dir = Path.home() / ".cache" / "sdm-lab-audio-mcp"
    else:
        build_dir = src.parent / ".build"

    # Prefer an existing Universal2 binary (`macos_coreaudio_tap`), else arch-specific cached binary
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"
    universal_bin = build_dir / "macos_coreaudio_tap"
    arch_bin = build_dir / f"macos_coreaudio_tap_{arch}"

    if not force_rebuild and universal_bin.exists() and universal_bin.stat().st_mtime >= src.stat().st_mtime:
        return universal_bin
    if not force_rebuild and arch_bin.exists() and arch_bin.stat().st_mtime >= src.stat().st_mtime:
        return arch_bin

    build_dir.mkdir(parents=True, exist_ok=True)
    target_triple = f"{arch}-apple-macosx13.0"
    proc = subprocess.run(
        [
            "swiftc",
            "-O",
            "-target",
            target_triple,
            str(src),
            "-framework",
            "CoreAudio",
            "-framework",
            "AudioToolbox",
            "-framework",
            "Foundation",
            "-o",
            str(arch_bin),
        ],
        capture_output=True,
        text=True,
        timeout=90.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to compile native CoreAudio tap helper ({src}) for {target_triple}:\n"
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return arch_bin


def discover_coreaudio_targets(timeout_s: float = 10.0) -> dict[str, Any]:
    """Query all CoreAudio HAL devices (including output-only UIDs) and active audio processes."""
    if platform.system() != "Darwin":
        return {
            "available": False,
            "process_tap_supported": False,
            "error": "Non-macOS host",
            "devices": [],
            "processes": [],
        }
    try:
        binary = ensure_tap_helper_binary()
        proc = subprocess.run(
            [str(binary), "list"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {
                "available": False,
                "process_tap_supported": False,
                "error": proc.stderr.strip() or f"Helper exit {proc.returncode}",
                "devices": [],
                "processes": [],
            }
        raw = json.loads(proc.stdout)
        devices = [CoreAudioDeviceDetail.model_validate(d) for d in raw.get("devices", [])]
        processes = [CoreAudioProcessInfo.model_validate(p) for p in raw.get("processes", [])]
        return {
            "available": True,
            "macos_version": raw.get("macos_version"),
            "process_tap_supported": bool(raw.get("process_tap_supported", False)),
            "devices": devices,
            "processes": processes,
        }
    except Exception as exc:
        return {
            "available": False,
            "process_tap_supported": False,
            "error": str(exc),
            "devices": [],
            "processes": [],
        }


def _build_capture_cmd(
    binary: Path,
    mode: str,
    output_wav: Path,
    duration_s: float,
    pid: int | None = None,
    bundle_id: str | None = None,
    device_uid: str | None = None,
    device_name: str | None = None,
    stream_index: int = 0,
) -> list[str]:
    cmd = [
        str(binary),
        "capture",
        "--mode",
        mode,
        "--duration",
        f"{duration_s:.4f}",
        "--output",
        str(output_wav),
        "--stream",
        str(stream_index),
    ]
    if pid is not None:
        cmd.extend(["--pid", str(pid)])
    if bundle_id:
        cmd.extend(["--bundle-id", bundle_id])
    if device_uid:
        cmd.extend(["--device-uid", device_uid])
    if device_name:
        cmd.extend(["--device-name", device_name])
    return cmd


def capture_coreaudio_tap(
    mode: str,
    duration_s: float,
    output_wav: Path | None = None,
    pid: int | None = None,
    bundle_id: str | None = None,
    device_uid: str | None = None,
    device_name: str | None = None,
    stream_index: int = 0,
) -> dict[str, Any]:
    """Run a synchronous CoreAudio Process/Device/Global tap capture into a float32 WAV file."""
    binary = ensure_tap_helper_binary()
    if output_wav is None:
        tmp = tempfile.NamedTemporaryFile(prefix="coreaudio_tap_", suffix=".wav", delete=False)
        tmp.close()
        output_wav = Path(tmp.name)

    cmd = _build_capture_cmd(
        binary=binary,
        mode=mode,
        output_wav=output_wav,
        duration_s=duration_s,
        pid=pid,
        bundle_id=bundle_id,
        device_uid=device_uid,
        device_name=device_name,
        stream_index=stream_index,
    )
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=max(10.0, duration_s + 15.0),
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    if not stdout:
        raise RuntimeError(
            f"CoreAudio tap helper produced no output (exit={proc.returncode}): {proc.stderr.strip()}"
        )
    payload = json.loads(stdout)
    if proc.returncode != 0 or payload.get("status") != "ok":
        raise RuntimeError(payload.get("error") or f"CoreAudio tap capture failed: {stdout}")
    return payload


def capture_coreaudio_taps_multi(
    taps: list[dict[str, Any]],
) -> dict[str, Any]:
    """Capture multiple CoreAudio taps inside ONE native process aligned by hardware mHostTime."""
    binary = ensure_tap_helper_binary()
    max_dur = max((float(t.get("duration_s", 2.0)) for t in taps), default=2.0)

    spec_file = tempfile.NamedTemporaryFile(
        prefix="coreaudio_multi_spec_",
        suffix=".json",
        mode="w",
        encoding="utf-8",
        delete=False,
    )
    try:
        json.dump({"taps": taps}, spec_file, indent=2)
        spec_file.close()
        proc = subprocess.run(
            [str(binary), "capture-multi", "--spec-json", spec_file.name],
            capture_output=True,
            text=True,
            timeout=max(12.0, max_dur + 18.0),
            check=False,
        )
    finally:
        Path(spec_file.name).unlink(missing_ok=True)

    stdout = (proc.stdout or "").strip()
    if not stdout:
        raise RuntimeError(
            f"CoreAudio capture-multi produced no output (exit={proc.returncode}): {proc.stderr.strip()}"
        )
    payload = json.loads(stdout)
    if proc.returncode != 0 and not payload.get("results"):
        raise RuntimeError(payload.get("error") or f"CoreAudio capture-multi failed: {stdout}")
    return payload


class CoreAudioTapRecorder:
    """Non-blocking background CoreAudio tap session (runs helper until stop() sends SIGTERM)."""

    def __init__(
        self,
        mode: str,
        output_wav: Path,
        pid: int | None = None,
        bundle_id: str | None = None,
        device_uid: str | None = None,
        device_name: str | None = None,
        stream_index: int = 0,
        max_duration_s: float = 0.0,
    ) -> None:
        self.mode = mode
        self.output_wav = output_wav
        self.pid = pid
        self.bundle_id = bundle_id
        self.device_uid = device_uid
        self.device_name = device_name
        self.stream_index = stream_index
        self.max_duration_s = max_duration_s
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> None:
        binary = ensure_tap_helper_binary()
        self.output_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = _build_capture_cmd(
            binary=binary,
            mode=self.mode,
            output_wav=self.output_wav,
            duration_s=self.max_duration_s,
            pid=self.pid,
            bundle_id=self.bundle_id,
            device_uid=self.device_uid,
            device_name=self.device_name,
            stream_index=self.stream_index,
        )
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def stop(self, timeout_s: float = 10.0) -> dict[str, Any]:
        if self._proc is None:
            raise RuntimeError("CoreAudioTapRecorder is not running.")
        proc = self._proc
        self._proc = None
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()

        text = (stdout or "").strip()
        if not text:
            raise RuntimeError(f"CoreAudio tap session produced no output: {(stderr or '').strip()}")
        payload = json.loads(text)
        if payload.get("status") != "ok":
            raise RuntimeError(payload.get("error") or f"CoreAudio tap session error: {text}")
        return payload
