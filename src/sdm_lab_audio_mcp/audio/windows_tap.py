"""Python bridge to the native Windows 10/11 WASAPI Device & Process Loopback CLI helper."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from sdm_lab_audio_mcp.models import CoreAudioDeviceDetail, CoreAudioProcessInfo


def _locate_windows_cpp_source() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "native" / "windows_wasapi_tap.cpp",
        here.parents[1] / "_bundled" / "windows_wasapi_tap.cpp",
        Path.cwd() / "native" / "windows_wasapi_tap.cpp",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def ensure_windows_tap_binary(force_rebuild: bool = False) -> Path:
    """Locate or auto-compile `windows_wasapi_tap.exe` on Windows."""
    if platform.system() != "Windows":
        raise RuntimeError(f"Windows WASAPI Tap is only supported on Windows 10/11 (host is {platform.system()}).")

    env_bin = os.environ.get("SDM_LAB_WINDOWS_TAP_BIN")
    if env_bin and not force_rebuild:
        p_env = Path(env_bin).expanduser()
        if p_env.exists():
            return p_env

    here = Path(__file__).resolve()
    prebuilt_candidates = [
        here.parents[3] / "native" / ".build" / "windows_wasapi_tap.exe",
        here.parents[1] / "_bundled" / "windows_wasapi_tap.exe",
        Path.home() / ".cache" / "sdm-lab-audio-mcp" / "windows_wasapi_tap.exe",
    ]
    src = _locate_windows_cpp_source()

    if not force_rebuild:
        for cand in prebuilt_candidates:
            if cand.exists():
                if not src.exists() or cand.stat().st_mtime >= src.stat().st_mtime:
                    return cand

    if not src.exists():
        raise FileNotFoundError(
            f"Windows WASAPI tap helper source not found ({src}). "
            "Set SDM_LAB_WINDOWS_TAP_BIN to a prebuilt windows_wasapi_tap.exe from GitHub Releases."
        )

    out_dir = (
        Path.home() / ".cache" / "sdm-lab-audio-mcp"
        if src.parent.name == "_bundled"
        else src.parent / ".build"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = out_dir / "windows_wasapi_tap.exe"

    # Try MSVC cl.exe, then clang++, then g++ (MinGW)
    if shutil.which("cl"):
        cmd = [
            "cl",
            "/nologo",
            "/std:c++17",
            "/O2",
            "/EHsc",
            "/DUNICODE",
            "/D_UNICODE",
            str(src),
            f"/Fe:{binary}",
            "/link",
            "ole32.lib",
            "mmdevapi.lib",
            "uuid.lib",
        ]
    elif shutil.which("clang++"):
        cmd = [
            "clang++",
            "-std=c++17",
            "-O2",
            "-DUNICODE",
            "-D_UNICODE",
            str(src),
            "-lole32",
            "-lmmdevapi",
            "-luuid",
            "-o",
            str(binary),
        ]
    elif shutil.which("g++"):
        cmd = [
            "g++",
            "-std=c++17",
            "-O2",
            "-DUNICODE",
            "-D_UNICODE",
            str(src),
            "-lole32",
            "-lmmdevapi",
            "-luuid",
            "-o",
            str(binary),
        ]
    else:
        raise RuntimeError(
            "No C++ compiler (cl/clang++/g++) found to build windows_wasapi_tap.exe. "
            "Download the prebuilt windows-x64-tap-helper from GitHub Releases and set SDM_LAB_WINDOWS_TAP_BIN."
        )

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90.0, check=False, cwd=str(out_dir))
    if proc.returncode != 0 or not binary.exists():
        raise RuntimeError(
            f"Failed to compile windows_wasapi_tap.exe:\n{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return binary


def discover_windows_targets(timeout_s: float = 10.0) -> dict[str, Any]:
    """Query active Windows WASAPI endpoints and audio session processes."""
    if platform.system() != "Windows":
        return {
            "available": False,
            "backend": None,
            "process_tap_supported": False,
            "os_version": platform.platform(),
            "devices": [],
            "processes": [],
            "error": f"Windows WASAPI tap discovery requires Windows (host is {platform.system()}).",
        }

    try:
        binary = ensure_windows_tap_binary()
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
                "backend": "wasapi",
                "process_tap_supported": False,
                "os_version": platform.platform(),
                "devices": [],
                "processes": [],
                "error": (proc.stderr or proc.stdout or "windows_wasapi_tap list failed").strip(),
            }
        payload = json.loads(proc.stdout)
        devices = [CoreAudioDeviceDetail.model_validate(d) for d in payload.get("devices", [])]
        processes = [CoreAudioProcessInfo.model_validate(p) for p in payload.get("processes", [])]
        return {
            "available": True,
            "backend": "wasapi",
            "process_tap_supported": bool(payload.get("process_tap_supported", False)),
            "os_version": payload.get("os_version", platform.platform()),
            "devices": devices,
            "processes": processes,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "backend": "wasapi",
            "process_tap_supported": False,
            "os_version": platform.platform(),
            "devices": [],
            "processes": [],
            "error": str(exc),
        }


def capture_windows_tap(
    mode: str,
    duration_s: float,
    output_wav: Path | None = None,
    pid: int | None = None,
    device_uid: str | None = None,
    device_name: str | None = None,
) -> dict[str, Any]:
    """Capture audio synchronously via Windows WASAPI Device or Process Loopback."""
    binary = ensure_windows_tap_binary()
    if output_wav is None:
        fd, tmp_name = tempfile.mkstemp(prefix="sdm_win_tap_", suffix=".wav")
        os.close(fd)
        Path(tmp_name).unlink(missing_ok=True)
        out_path = Path(tmp_name)
    else:
        out_path = Path(output_wav).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(binary), "capture", "--mode", mode, "--duration", f"{duration_s:.3f}", "--output", str(out_path)]
    if pid is not None:
        cmd.extend(["--pid", str(int(pid))])
    if device_uid:
        cmd.extend(["--device-id", device_uid])
    elif device_name:
        cmd.extend(["--device-name", device_name])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=max(15.0, duration_s + 15.0),
        check=False,
    )
    raw = (proc.stdout or "").strip()
    if not raw:
        raise RuntimeError(f"windows_wasapi_tap failed (rc={proc.returncode}): {(proc.stderr or '').strip()}")
    payload = json.loads(raw)
    if payload.get("status") != "ok":
        raise RuntimeError(payload.get("error") or "windows_wasapi_tap capture error")
    return payload


class WindowsTapRecorder:
    """Non-blocking background Windows WASAPI loopback/process recorder."""

    def __init__(
        self,
        mode: str,
        output_wav: Path,
        pid: int | None = None,
        device_uid: str | None = None,
        device_name: str | None = None,
        max_duration_s: float = 600.0,
    ) -> None:
        self.mode = mode
        self.output_wav = Path(output_wav).expanduser().resolve()
        self.pid = pid
        self.device_uid = device_uid
        self.device_name = device_name
        self.max_duration_s = max_duration_s
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> None:
        binary = ensure_windows_tap_binary()
        self.output_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(binary),
            "capture",
            "--mode",
            self.mode,
            "--duration",
            f"{self.max_duration_s:.3f}",
            "--stdin-stop",
            "--output",
            str(self.output_wav),
        ]
        if self.pid is not None:
            cmd.extend(["--pid", str(int(self.pid))])
        if self.device_uid:
            cmd.extend(["--device-id", self.device_uid])
        elif self.device_name:
            cmd.extend(["--device-name", self.device_name])
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def stop(self) -> dict[str, Any]:
        if self._proc is None:
            return {"status": "error", "error": "WindowsTapRecorder was not started"}
        proc = self._proc
        self._proc = None
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        try:
            stdout, _ = proc.communicate(timeout=4.0)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                proc.terminate()
            stdout, _ = proc.communicate(timeout=4.0)
        if stdout and stdout.strip():
            try:
                return json.loads(stdout.strip())
            except Exception:
                pass
        return {
            "status": "ok" if self.output_wav.exists() else "error",
            "output_wav": str(self.output_wav),
            "sample_rate": 48000,
        }
