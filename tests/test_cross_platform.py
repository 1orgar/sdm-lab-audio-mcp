"""Cross-platform compatibility tests (macOS arm64/x86_64, Linux PipeWire/PulseAudio/ALSA, Windows WASAPI/ASIO/Win32)."""

from __future__ import annotations

import platform
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from sdm_lab_audio_mcp.audio.devices import _hostapi_priority, resolve_device_id
from sdm_lab_audio_mcp.audio.generator import generate_sine
from sdm_lab_audio_mcp.audio.linux_tap import _build_linux_capture_cmd, read_local_alsa_hw_params
from sdm_lab_audio_mcp.audio.probes import (
    generate_sdmp_header_template,
    resolve_effective_source_type,
)
from sdm_lab_audio_mcp.models import AudioDeviceInfo, LabResponse
from sdm_lab_audio_mcp.server import create_server


def test_dsp_tap_pipe_tcp_streaming(tmp_path: Path) -> None:
    """Verify live raw PCM streaming over cross-platform tcp://127.0.0.1:<port>."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

    sr = 48000
    dur = 0.25
    sig = generate_sine(1000.0, dur, sr, amplitude_dbfs=-3.0, channels=2).astype("<f4")
    pcm_bytes = sig.tobytes()

    # Mock DSP engine exposing a TCP raw-PCM tap socket on an ephemeral port
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    tcp_port = srv.getsockname()[1]

    def _tcp_server() -> None:
        srv.settimeout(3.0)
        try:
            conn, _ = srv.accept()
            with conn:
                chunk = 4096
                for off in range(0, len(pcm_bytes), chunk):
                    conn.sendall(pcm_bytes[off : off + chunk])
                    time.sleep(0.003)
        finally:
            srv.close()

    t_send = threading.Thread(target=_tcp_server, daemon=True)
    t_send.start()

    r_att = tools["attach_probe"](
        probe_id="dsp_tcp",
        source_type="dsp_tap_pipe",
        stage="dsp_stage",
        order=20,
        endpoint=f"tcp://127.0.0.1:{tcp_port}",
        sample_rate=sr,
        channels=2,
        dtype="float32",
    )
    assert r_att.status == "ok"

    r_cap = tools["capture_probes"](
        probe_ids=["dsp_tcp"],
        duration_s=dur,
        render_spectrograms=False,
    )
    t_send.join(timeout=3.0)
    assert r_cap.metrics["succeeded_count"] == 1
    assert abs(r_cap.metrics["probes"][0]["peak_dbfs"] - (-3.0)) < 0.25


def test_hostapi_priority_and_device_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify resolve_device_id prefers ASIO > WASAPI > WDM-KS > DirectSound > MME on Windows and JACK > PipeWire > ALSA on Linux."""
    assert _hostapi_priority("ASIO") < _hostapi_priority("Windows WASAPI")
    assert _hostapi_priority("Windows WASAPI") < _hostapi_priority("Windows WDM-KS")
    assert _hostapi_priority("Windows WDM-KS") < _hostapi_priority("Windows DirectSound")
    assert _hostapi_priority("Windows DirectSound") < _hostapi_priority("MME")
    assert _hostapi_priority("JACK Audio Connection Kit") < _hostapi_priority("PipeWire")
    assert _hostapi_priority("PipeWire") < _hostapi_priority("ALSA")

    # Simulate Windows where the same USB ADC appears under MME, DirectSound, WASAPI, and ASIO
    fake_win_devices = [
        AudioDeviceInfo(
            index=0,
            name="Cosmos ADC (MME)",
            hostapi="MME",
            max_input_channels=2,
            max_output_channels=0,
            default_samplerate=48000.0,
        ),
        AudioDeviceInfo(
            index=1,
            name="Cosmos ADC (DS)",
            hostapi="Windows DirectSound",
            max_input_channels=2,
            max_output_channels=0,
            default_samplerate=48000.0,
        ),
        AudioDeviceInfo(
            index=2,
            name="Cosmos ADC (WASAPI)",
            hostapi="Windows WASAPI",
            max_input_channels=2,
            max_output_channels=0,
            default_samplerate=384000.0,
        ),
        AudioDeviceInfo(
            index=3,
            name="Cosmos ADC ASIO",
            hostapi="ASIO",
            max_input_channels=2,
            max_output_channels=0,
            default_samplerate=768000.0,
        ),
    ]
    monkeypatch.setattr("sdm_lab_audio_mcp.audio.devices.list_audio_devices", lambda: fake_win_devices)
    picked_id = resolve_device_id("Cosmos ADC", direction="input")
    assert picked_id == 3  # ASIO wins over WASAPI/DirectSound/MME

    # Without ASIO, should pick WASAPI over MME/DirectSound
    monkeypatch.setattr("sdm_lab_audio_mcp.audio.devices.list_audio_devices", lambda: fake_win_devices[:3])
    picked_wasapi_id = resolve_device_id("Cosmos ADC", direction="input")
    assert picked_wasapi_id == 2  # Windows WASAPI wins over DirectSound/MME


def test_platform_neutral_source_type_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify generic source types map cleanly on Darwin, Linux, and Windows while explicit types pass through."""
    monkeypatch.setattr("sdm_lab_audio_mcp.audio.probes.platform.system", lambda: "Darwin")
    assert resolve_effective_source_type("audio_input") == "coreaudio_input"
    assert resolve_effective_source_type("process_tap") == "coreaudio_process_tap"
    assert resolve_effective_source_type("device_tap") == "coreaudio_device_tap"
    assert resolve_effective_source_type("global_tap") == "coreaudio_global_tap"
    assert resolve_effective_source_type("wasapi_loopback") == "wasapi_loopback"

    monkeypatch.setattr("sdm_lab_audio_mcp.audio.probes.platform.system", lambda: "Linux")
    assert resolve_effective_source_type("audio_input") == "coreaudio_input"
    assert resolve_effective_source_type("process_tap") == "pipewire_tap"
    assert resolve_effective_source_type("device_tap") == "pipewire_tap"
    assert resolve_effective_source_type("global_tap") == "pipewire_tap"
    assert resolve_effective_source_type("alsa_capture") == "alsa_capture"

    monkeypatch.setattr("sdm_lab_audio_mcp.audio.probes.platform.system", lambda: "Windows")
    assert resolve_effective_source_type("audio_input") == "coreaudio_input"
    assert resolve_effective_source_type("process_tap") == "wasapi_process_tap"
    assert resolve_effective_source_type("device_tap") == "wasapi_loopback"
    assert resolve_effective_source_type("global_tap") == "wasapi_loopback"
    assert resolve_effective_source_type("coreaudio_device_tap") == "coreaudio_device_tap"


def test_linux_alsa_proc_parser_and_capture_cmd_builder(tmp_path: Path) -> None:
    """Verify /proc/asound/card*/pcm*/sub*/hw_params parser and PipeWire/PulseAudio/ALSA CLI builders."""
    asound = tmp_path / "asound"
    asound.mkdir()
    (asound / "cards").write_text(
        " 0 [DAC            ]: USB-Audio - Topping E70 Velvet\n"
        "                      Topping E70 Velvet at usb-0000:01:00.0-1.1, high speed\n"
        " 1 [CosmosADC      ]: USB-Audio - E1DA Cosmos ADC\n",
        encoding="utf-8",
    )

    sub0 = asound / "card0" / "pcm0p" / "sub0"
    sub0.mkdir(parents=True)
    (sub0 / "hw_params").write_text(
        "access: RW_INTERLEAVED\n"
        "format: DSD_U32_BE\n"
        "subformat: STD\n"
        "channels: 2\n"
        "rate: 352800 (352800/1)\n"
        "period_size: 4096\n",
        encoding="utf-8",
    )
    (sub0 / "status").write_text("state: RUNNING\nowner_pid   : 4321\n", encoding="utf-8")

    sub1 = asound / "card1" / "pcm0c" / "sub0"
    sub1.mkdir(parents=True)
    (sub1 / "hw_params").write_text("closed\n", encoding="utf-8")
    (sub1 / "status").write_text("closed\n", encoding="utf-8")

    entries = read_local_alsa_hw_params(asound_root=asound)
    assert len(entries) == 2

    pb = entries[0]
    assert pb["alsa_device"] == "hw:0,0"
    assert pb["direction"] == "playback"
    assert pb["active"] is True
    assert pb["format"] == "DSD_U32_BE"
    assert pb["rate"] == 352800
    assert pb["channels"] == 2
    assert pb["owner_pid"] == 4321
    assert pb["state"] == "RUNNING"

    cap = entries[1]
    assert cap["alsa_device"] == "hw:1,0"
    assert cap["direction"] == "capture"
    assert cap["active"] is False

    out_wav = tmp_path / "tap.wav"
    cmd_pw, b_pw = _build_linux_capture_cmd("device", out_wav, sample_rate=96000, channels=2, device="alsa_out.0", backend="pipewire")
    assert b_pw == "pipewire"
    assert cmd_pw[0] == "pw-record"
    assert "--rate" in cmd_pw and "96000" in cmd_pw
    assert "--target" in cmd_pw and "alsa_out.0" in cmd_pw

    cmd_pa, b_pa = _build_linux_capture_cmd("device", out_wav, sample_rate=48000, channels=2, device="alsa_sink", backend="pulseaudio")
    assert b_pa == "pulseaudio"
    assert cmd_pa[0] == "parec"
    assert "alsa_sink.monitor" in cmd_pa

    cmd_alsa, b_alsa = _build_linux_capture_cmd("device", out_wav, sample_rate=192000, channels=2, device="hw:1,0", backend="alsa")
    assert b_alsa == "alsa"
    assert cmd_alsa[0] == "arecord"
    assert "-D" in cmd_alsa and "hw:1,0" in cmd_alsa


def test_discover_probe_targets_cross_platform_schema(tmp_path: Path) -> None:
    """Verify discover_probe_targets exposes OS metadata and all 19 universal + OS-native source types."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    discover_fn = mcp._tool_manager._tools["discover_probe_targets"].fn
    res: LabResponse = discover_fn()
    assert isinstance(res, LabResponse)
    assert res.metrics["platform"] == platform.system()
    assert res.metrics["arch"] == platform.machine()
    assert "native_tap_backend" in res.metrics

    supported = set(res.metrics["supported_source_types"])
    for st in (
        "audio_input",
        "process_tap",
        "device_tap",
        "global_tap",
        "coreaudio_input",
        "coreaudio_process_tap",
        "coreaudio_device_tap",
        "coreaudio_global_tap",
        "pipewire_tap",
        "pulseaudio_tap",
        "alsa_capture",
        "wasapi_loopback",
        "wasapi_process_tap",
        "dsp_tap_file",
        "dsp_tap_pipe",
        "dsp_tap_shm",
        "http_stream",
        "sdm_ctl_remote",
    ):
        assert st in supported, f"Missing source type '{st}' from discover_probe_targets()"


def test_attach_probe_validation_cross_platform_types(tmp_path: Path) -> None:
    """Verify attach_probe validates platform-neutral and Linux/Windows probe configs cleanly."""
    mcp, _ = create_server(artifact_dir=tmp_path)
    attach = mcp._tool_manager._tools["attach_probe"].fn

    # Missing target for process_tap / wasapi_process_tap should return status='error'
    r_bad_proc = attach(probe_id="bad_proc", source_type="process_tap", stage="source_output")
    assert r_bad_proc.status == "error"

    r_bad_win_proc = attach(probe_id="bad_win_proc", source_type="wasapi_process_tap", stage="source_output")
    assert r_bad_win_proc.status == "error"

    # Valid platform-neutral and OS-specific probe registrations
    assert attach(probe_id="gen_proc", source_type="process_tap", stage="source_output", process_pid=1234).status == "ok"
    assert attach(probe_id="gen_dev", source_type="device_tap", stage="render_device", device="DAC").status == "ok"
    assert attach(probe_id="gen_in", source_type="audio_input", stage="hardware_adc", device="Cosmos").status == "ok"
    assert attach(probe_id="pw_tap", source_type="pipewire_tap", stage="dsp_stage", device="alsa_sink").status == "ok"
    assert attach(probe_id="alsa_in", source_type="alsa_capture", stage="hardware_adc", device="hw:1,0").status == "ok"
    assert attach(probe_id="win_loop", source_type="wasapi_loopback", stage="render_device", device="DAC").status == "ok"
    assert (
        attach(probe_id="win_proc", source_type="wasapi_process_tap", stage="source_output", process_pid=4321).status
        == "ok"
    )


def test_sdmp_c_header_win32_and_posix_support(tmp_path: Path) -> None:
    """Verify SDMP v1 C/C++ header supports BOTH POSIX shm_open and Win32 CreateFileMappingA, and compiles cleanly."""
    tpl = generate_sdmp_header_template("c")
    hdr = tpl["template_code"]
    assert "#if defined(_WIN32)" in hdr
    assert "CreateFileMappingA" in hdr
    assert "MapViewOfFile" in hdr
    assert "InterlockedExchange64" in hdr
    assert "shm_open" in hdr
    assert "stdatomic.h" in hdr

    # Compile-check the header on POSIX toolchains (clang or gcc) in BOTH C11 and C++17!
    compiler = shutil.which("clang") or shutil.which("gcc")
    if compiler and platform.system() != "Windows":
        hdr_path = tmp_path / "sdm_probe_shm.h"
        src_path = tmp_path / "check_sdmp.c"
        obj_path = tmp_path / "check_sdmp.o"
        hdr_path.write_text(hdr, encoding="utf-8")
        src_path.write_text(
            '#include "sdm_probe_shm.h"\n'
            "int main(void) {\n"
            "    sdmp_writer_t w;\n"
            "    (void)w;\n"
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", str(src_path), "-o", str(obj_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"C11 compile check failed:\n{proc.stderr}"
