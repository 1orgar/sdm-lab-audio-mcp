"""Native Linux audio-chain discovery & tapping (PipeWire, PulseAudio, and local ALSA /proc/asound)."""

from __future__ import annotations

import json
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from sdm_lab_audio_mcp.models import CoreAudioDeviceDetail, CoreAudioProcessInfo


def read_local_alsa_hw_params(asound_root: Path | None = None) -> list[dict[str, Any]]:
    """Read local Linux ALSA /proc/asound/card*/pcm*/sub*/hw_params directly (zero external deps)."""
    asound_root = asound_root if asound_root is not None else Path("/proc/asound")
    if not asound_root.exists():
        return []

    card_names: dict[str, str] = {}
    cards_file = asound_root / "cards"
    if cards_file.exists():
        try:
            for line in cards_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"^\s*(\d+)\s+\[([^\]]+)\]:\s*(.+)$", line)
                if m:
                    card_names[f"card{m.group(1)}"] = f"{m.group(2).strip()} ({m.group(3).strip()})"
        except OSError:
            pass

    entries: list[dict[str, Any]] = []
    for hw_file in sorted(asound_root.glob("card*/pcm*/sub*/hw_params")):
        try:
            text = hw_file.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        card_dir = hw_file.parents[2].name
        pcm_dir = hw_file.parents[1].name
        sub_dir = hw_file.parent.name
        card_num = card_dir.replace("card", "")
        m_pcm = re.match(r"pcm(\d+)([pc])", pcm_dir)
        dev_num = m_pcm.group(1) if m_pcm else "0"
        direction = "playback" if (m_pcm and m_pcm.group(2) == "p") else "capture"

        status_file = hw_file.parent / "status"
        state_val = "closed"
        owner_pid: int | None = None
        if status_file.exists():
            try:
                st_txt = status_file.read_text(encoding="utf-8", errors="ignore")
                for ln in st_txt.splitlines():
                    if ln.startswith("state:"):
                        state_val = ln.split(":", 1)[1].strip()
                    elif ln.startswith("owner_pid"):
                        pid_str = ln.split(":", 1)[1].strip()
                        if pid_str.isdigit():
                            owner_pid = int(pid_str)
            except OSError:
                pass

        parsed: dict[str, Any] = {
            "alsa_device": f"hw:{card_num},{dev_num}",
            "card": card_dir,
            "card_name": card_names.get(card_dir, card_dir),
            "pcm": pcm_dir,
            "subdevice": sub_dir,
            "direction": direction,
            "state": state_val,
            "owner_pid": owner_pid,
            "active": text.lower() != "closed" and bool(text),
            "access": None,
            "format": None,
            "channels": None,
            "rate": None,
        }
        if parsed["active"]:
            for ln in text.splitlines():
                if ":" not in ln:
                    continue
                k, v = [p.strip() for p in ln.split(":", 1)]
                if k == "access":
                    parsed["access"] = v
                elif k == "format":
                    parsed["format"] = v
                elif k == "channels" and v.isdigit():
                    parsed["channels"] = int(v)
                elif k == "rate":
                    m_r = re.match(r"(\d+)", v)
                    if m_r:
                        parsed["rate"] = int(m_r.group(1))
        entries.append(parsed)
    return entries


def _discover_pipewire(timeout_s: float = 4.0) -> tuple[list[CoreAudioDeviceDetail], list[CoreAudioProcessInfo]] | None:
    if not shutil.which("pw-dump"):
        return None
    try:
        proc = subprocess.run(
            ["pw-dump"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        objs = json.loads(proc.stdout)
    except Exception:
        return None

    devices: list[CoreAudioDeviceDetail] = []
    processes: list[CoreAudioProcessInfo] = []

    for obj in objs:
        if not isinstance(obj, dict) or obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info") or {}
        props = info.get("props") or {}
        mclass = str(props.get("media.class", ""))
        oid = int(obj.get("id", 0))
        state = str(info.get("state", "")).lower()

        if mclass in ("Audio/Sink", "Audio/Source", "Audio/Duplex"):
            name = str(props.get("node.description") or props.get("node.nick") or props.get("node.name") or f"pw_{oid}")
            uid = str(props.get("node.name") or f"pw:{oid}")
            ch = int(props.get("audio.channels", 2) or 2)
            rate_str = str(props.get("audio.rate", 48000) or "48000")
            try:
                sr = float(rate_str.split("/")[-1])
            except ValueError:
                sr = 48000.0
            is_sink = mclass in ("Audio/Sink", "Audio/Duplex")
            is_src = mclass in ("Audio/Source", "Audio/Duplex")
            devices.append(
                CoreAudioDeviceDetail(
                    object_id=oid,
                    uid=uid,
                    name=name,
                    manufacturer="PipeWire",
                    nominal_sample_rate=sr,
                    input_channels=ch if is_src else 0,
                    output_channels=ch if is_sink else 0,
                    output_streams=1 if is_sink else 0,
                    transport_type="pipewire",
                    hog_pid=-1,
                    is_alive=True,
                    is_running=(state == "running"),
                    is_non_mixable=False,
                    stream_format_summary=f"{int(sr)} Hz, {ch}ch, float32 pipewire ({mclass})",
                    tap_capable=is_sink and bool(shutil.which("pw-record")),
                )
            )
        elif mclass == "Stream/Output/Audio":
            pid = int(props.get("application.process.id", 0) or 0)
            app = str(props.get("application.name") or props.get("node.name") or f"pw_stream_{oid}")
            processes.append(
                CoreAudioProcessInfo(
                    object_id=oid,
                    pid=pid,
                    bundle_id=app,
                    is_running_output=(state == "running"),
                )
            )
    return devices, processes


def _discover_pulseaudio(timeout_s: float = 4.0) -> tuple[list[CoreAudioDeviceDetail], list[CoreAudioProcessInfo]] | None:
    if not shutil.which("pactl"):
        return None
    devices: list[CoreAudioDeviceDetail] = []
    processes: list[CoreAudioProcessInfo] = []
    try:
        p_sinks = subprocess.run(
            ["pactl", "-f", "json", "list", "sinks"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if p_sinks.returncode == 0 and p_sinks.stdout.strip():
            for s in json.loads(p_sinks.stdout):
                spec = s.get("sample_specification") or ""
                m_sr = re.search(r"(\d+)\s*Hz", spec)
                sr = float(m_sr.group(1)) if m_sr else 48000.0
                ch = int((s.get("channel_map") or "l,r").count(",") + 1)
                devices.append(
                    CoreAudioDeviceDetail(
                        object_id=int(s.get("index", 0)),
                        uid=str(s.get("name", "")),
                        name=str(s.get("description") or s.get("name") or "pulse_sink"),
                        manufacturer="PulseAudio",
                        nominal_sample_rate=sr,
                        input_channels=0,
                        output_channels=ch,
                        output_streams=1,
                        transport_type="pulseaudio",
                        is_alive=True,
                        is_running=(str(s.get("state", "")).upper() == "RUNNING"),
                        stream_format_summary=spec or f"{int(sr)} Hz, {ch}ch pulseaudio",
                        tap_capable=bool(shutil.which("parec")),
                    )
                )
        p_inputs = subprocess.run(
            ["pactl", "-f", "json", "list", "sink-inputs"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if p_inputs.returncode == 0 and p_inputs.stdout.strip():
            for si in json.loads(p_inputs.stdout):
                props = si.get("properties") or {}
                pid = int(props.get("application.process.id", 0) or 0)
                app = str(props.get("application.name") or props.get("media.name") or f"sink_input_{si.get('index', 0)}")
                processes.append(
                    CoreAudioProcessInfo(
                        object_id=int(si.get("index", 0)),
                        pid=pid,
                        bundle_id=app,
                        is_running_output=not bool(si.get("corked", False)),
                    )
                )
        return devices, processes
    except Exception:
        return None


def discover_linux_targets(timeout_s: float = 5.0) -> dict[str, Any]:
    """Discover tappable Linux audio targets across PipeWire, PulseAudio, and local ALSA /proc/asound."""
    if platform.system() != "Linux":
        return {
            "available": False,
            "backend": None,
            "process_tap_supported": False,
            "devices": [],
            "processes": [],
            "alsa_local_hw_params": [],
            "error": f"Linux tap discovery requires Linux (host is {platform.system()}).",
        }

    alsa_hw = read_local_alsa_hw_params()
    pw = _discover_pipewire(timeout_s=timeout_s)
    if pw is not None:
        devs, procs = pw
        return {
            "available": True,
            "backend": "pipewire",
            "process_tap_supported": bool(shutil.which("pw-record")),
            "devices": devs,
            "processes": procs,
            "alsa_local_hw_params": alsa_hw,
            "error": None,
        }

    pa = _discover_pulseaudio(timeout_s=timeout_s)
    if pa is not None:
        devs, procs = pa
        return {
            "available": True,
            "backend": "pulseaudio",
            "process_tap_supported": bool(shutil.which("parec")),
            "devices": devs,
            "processes": procs,
            "alsa_local_hw_params": alsa_hw,
            "error": None,
        }

    # Headless ALSA-only host (e.g. Raspberry Pi / sdm-ctl streamer)
    alsa_devs: list[CoreAudioDeviceDetail] = []
    for idx, hw in enumerate(alsa_hw):
        is_pb = hw["direction"] == "playback"
        alsa_devs.append(
            CoreAudioDeviceDetail(
                object_id=idx + 1,
                uid=hw["alsa_device"],
                name=f"{hw['card_name']} [{hw['alsa_device']} {hw['direction']}]",
                manufacturer="ALSA",
                nominal_sample_rate=float(hw["rate"] or 48000),
                input_channels=int(hw["channels"] or 2) if not is_pb else 0,
                output_channels=int(hw["channels"] or 2) if is_pb else 0,
                transport_type="alsa",
                hog_pid=int(hw["owner_pid"]) if hw["owner_pid"] is not None else -1,
                is_alive=True,
                is_running=bool(hw["active"]),
                is_non_mixable=bool(hw["active"] and hw["owner_pid"] is not None),
                stream_format_summary=(
                    f"{hw['rate']} Hz, {hw['channels']}ch, {hw['format']} {hw['access']} ({hw['state']})"
                    if hw["active"]
                    else f"ALSA {hw['direction']} ({hw['state']})"
                ),
                tap_capable=(not is_pb and bool(shutil.which("arecord"))),
            )
        )
    return {
        "available": bool(alsa_devs or shutil.which("arecord")),
        "backend": "alsa",
        "process_tap_supported": False,
        "devices": alsa_devs,
        "processes": [],
        "alsa_local_hw_params": alsa_hw,
        "error": None if alsa_devs else "PipeWire/PulseAudio not detected; ALSA /proc/asound empty.",
    }


def _build_linux_capture_cmd(
    mode: str,
    out_wav: Path,
    sample_rate: int = 48000,
    channels: int = 2,
    pid: int | None = None,
    bundle_id: str | None = None,
    device: str | None = None,
    backend: str = "auto",
) -> tuple[list[str], str]:
    """Construct the exact PipeWire (`pw-record`), PulseAudio (`parec`), or ALSA (`arecord`) command."""
    b_norm = backend.lower().strip()
    if b_norm == "auto":
        if shutil.which("pw-record"):
            b_norm = "pipewire"
        elif shutil.which("parec"):
            b_norm = "pulseaudio"
        elif shutil.which("arecord"):
            b_norm = "alsa"
        else:
            raise RuntimeError("No Linux capture CLI found (install pipewire-utils, pulseaudio-utils, or alsa-utils).")

    if b_norm == "pipewire":
        cmd = [
            "pw-record",
            "--format",
            "f32",
            "--rate",
            str(int(sample_rate)),
            "--channels",
            str(max(1, int(channels))),
        ]
        if mode == "process":
            disc = _discover_pipewire() or ([], [])
            target_id: str | None = None
            for pr in disc[1]:
                if pid is not None and pr.pid == pid:
                    target_id = str(pr.object_id)
                    break
                if bundle_id and bundle_id.lower() in pr.bundle_id.lower():
                    target_id = str(pr.object_id)
                    break
            if target_id is None:
                raise RuntimeError(f"No active PipeWire audio stream matched pid={pid} / app='{bundle_id}'.")
            cmd.extend(["--target", target_id])
        elif mode == "device" and device:
            cmd.extend(["-P", "stream.capture.sink=true", "--target", str(device)])
        else:
            cmd.extend(["-P", "stream.capture.sink=true"])
        cmd.append(str(out_wav))
        return cmd, "pipewire"

    if b_norm == "pulseaudio":
        cmd = [
            "parec",
            "--format=float32le",
            f"--rate={int(sample_rate)}",
            f"--channels={max(1, int(channels))}",
            "--file-format=wav",
        ]
        if mode == "process":
            disc = _discover_pulseaudio() or ([], [])
            si_idx: int | None = None
            for pr in disc[1]:
                if pid is not None and pr.pid == pid:
                    si_idx = pr.object_id
                    break
                if bundle_id and bundle_id.lower() in pr.bundle_id.lower():
                    si_idx = pr.object_id
                    break
            if si_idx is None:
                raise RuntimeError(f"No PulseAudio sink-input matched pid={pid} / app='{bundle_id}'.")
            cmd.append(f"--monitor-stream={si_idx}")
        elif mode == "device" and device:
            dev_mon = device if device.endswith(".monitor") else f"{device}.monitor"
            cmd.extend(["-d", dev_mon])
        else:
            cmd.extend(["-d", "@DEFAULT_MONITOR@"])
        cmd.append(str(out_wav))
        return cmd, "pulseaudio"

    if b_norm == "alsa":
        cmd = [
            "arecord",
            "-q",
            "-t",
            "wav",
            "-f",
            "FLOAT_LE",
            "-r",
            str(int(sample_rate)),
            "-c",
            str(max(1, int(channels))),
        ]
        if device:
            cmd.extend(["-D", str(device)])
        cmd.append(str(out_wav))
        return cmd, "alsa"

    raise ValueError(f"Unsupported Linux tap backend '{backend}'.")


def capture_linux_tap(
    mode: str,
    duration_s: float,
    output_wav: Path | None = None,
    sample_rate: int = 48000,
    channels: int = 2,
    pid: int | None = None,
    bundle_id: str | None = None,
    device: str | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Capture audio synchronously on Linux via PipeWire (`pw-record`), PulseAudio (`parec`), or ALSA (`arecord`)."""
    if platform.system() != "Linux":
        raise RuntimeError(f"Linux audio tap requires Linux (host is {platform.system()}).")

    if output_wav is None:
        fd, tmp_name = tempfile.mkstemp(prefix="sdm_linux_tap_", suffix=".wav")
        Path(tmp_name).unlink(missing_ok=True)
        out_path = Path(tmp_name)
        try:
            import os

            os.close(fd)
        except OSError:
            pass
    else:
        out_path = Path(output_wav).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd, used_backend = _build_linux_capture_cmd(
        mode=mode,
        out_wav=out_path,
        sample_rate=sample_rate,
        channels=channels,
        pid=pid,
        bundle_id=bundle_id,
        device=device,
        backend=backend,
    )

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(max(0.05, float(duration_s)))
        proc.send_signal(signal.SIGINT)
        try:
            _, stderr = proc.communicate(timeout=4.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            _, stderr = proc.communicate(timeout=3.0)
    except Exception:
        proc.kill()
        raise

    if not out_path.exists() or out_path.stat().st_size <= 44:
        raise RuntimeError(f"{used_backend} capture produced empty WAV: {(stderr or '').strip()}")

    return {
        "status": "ok",
        "backend": used_backend,
        "output_wav": str(out_path),
        "sample_rate": int(sample_rate),
        "channels": int(channels),
    }


class LinuxTapRecorder:
    """Non-blocking background Linux tap recorder (`pw-record` / `parec` / `arecord`)."""

    def __init__(
        self,
        mode: str,
        output_wav: Path,
        sample_rate: int = 48000,
        channels: int = 2,
        pid: int | None = None,
        bundle_id: str | None = None,
        device: str | None = None,
        backend: str = "auto",
        max_duration_s: float = 600.0,
    ) -> None:
        self.mode = mode
        self.output_wav = Path(output_wav).expanduser().resolve()
        self.sample_rate = int(sample_rate)
        self.channels = max(1, int(channels))
        self.pid = pid
        self.bundle_id = bundle_id
        self.device = device
        self.backend = backend
        self.max_duration_s = max_duration_s
        self._proc: subprocess.Popen[str] | None = None
        self._timer: threading.Timer | None = None
        self.used_backend: str = backend

    def start(self) -> None:
        self.output_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd, used = _build_linux_capture_cmd(
            mode=self.mode,
            out_wav=self.output_wav,
            sample_rate=self.sample_rate,
            channels=self.channels,
            pid=self.pid,
            bundle_id=self.bundle_id,
            device=self.device,
            backend=self.backend,
        )
        self.used_backend = used
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if self.max_duration_s > 0:
            self._timer = threading.Timer(self.max_duration_s, self._signal_stop)
            self._timer.daemon = True
            self._timer.start()

    def _signal_stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.send_signal(signal.SIGINT)
            except OSError:
                pass

    def stop(self) -> dict[str, Any]:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._proc is None:
            return {"status": "error", "error": "LinuxTapRecorder was not started"}
        proc = self._proc
        self._proc = None
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
                proc.communicate(timeout=4.0)
            except Exception:
                proc.terminate()
                proc.communicate(timeout=3.0)
        return {
            "status": "ok" if self.output_wav.exists() else "error",
            "backend": self.used_backend,
            "output_wav": str(self.output_wav),
            "sample_rate": self.sample_rate,
        }
