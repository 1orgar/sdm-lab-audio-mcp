# Installation & Setup Guide

This guide walks through installing **`sdm-lab-audio-mcp`** ([sdm-lab.org](https://sdm-lab.org)) on **macOS (Apple Silicon `arm64` & Intel `x86_64`)**, **Linux (PipeWire / PulseAudio / headless ALSA)**, and **Windows 10/11 (`x64`)**, configuring native OS audio taps, virtual loopbacks, E1DA Cosmos ADC hardware, lock-free Shared Memory (`SDMP v1`) DSP taps, and connecting the server to MCP clients (Antigravity, Claude Desktop, or custom stdio hosts).

---

## 1. Prerequisites by Operating System

### Common Requirement
- **Python 3.11+ & `uv`:**
  - macOS / Linux:
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    uv --version
    ```
  - Windows (PowerShell):
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    uv --version
    ```

### macOS — Apple Silicon (`arm64`) & Intel (`x86_64`)
- **macOS 13.0 Ventura+:** Native HAL discovery (`list`), PortAudio inputs/loopback, E1DA ADC, SHM/pipe/file/network probes, and all 37 DSP/plot tools.
- **macOS 14.2 Sonoma+ (Intel & Apple Silicon):** Lock-free SPSC native CoreAudio Process & Device Taps (`capture`, `capture-multi`) — zero dependency on macOS 15 `Synchronization`!
- **Prebuilt Universal2 binary** (`arm64` + `x86_64`) is published on GitHub Releases, or install Xcode Command Line Tools to auto-compile on first use:
  ```bash
  xcode-select --install
  swiftc --version
  ```
- **PortAudio:** Bundled in `sounddevice` wheels on macOS (`arm64` & `x86_64`); optionally `brew install portaudio`.

### Linux — Desktop (`x86_64` / `aarch64`) & Headless Raspberry Pi / `sdm-ctl`
- **PortAudio runtime:** `sudo apt install libportaudio2` (Debian/Ubuntu/RPi OS) or `sudo pacman -S portaudio` (Arch).
- **Native System/App Taps (auto-detected in priority order):**
  1. **PipeWire** (Ubuntu 22.10+, Fedora, Arch): `pipewire-utils` (`pw-dump`, `pw-record`).
  2. **PulseAudio**: `pulseaudio-utils` (`pactl`, `parec`).
  3. **Headless ALSA** (Raspberry Pi / `sdm-ctl` streamer): `/proc/asound/card*/pcm*/sub*/hw_params` is read directly with zero external tools; `alsa-utils` (`arecord`) enables direct `alsa_capture`.
- **Optional MPRIS2 media watcher:** `sudo apt install playerctl`.

### Windows 10 (2004+) & Windows 11 (`x64`)
- **Prebuilt Native WASAPI Tap Helper:** Download `sdm-lab-audio-mcp-v0.5.0-windows-x64-tap-helper.zip` from [GitHub Releases](https://github.com/1orgar/sdm-lab-audio-mcp/releases), extract `windows_wasapi_tap.exe`, and set `SDM_LAB_WINDOWS_TAP_BIN` (or place it in `native\.build\windows_wasapi_tap.exe`).
- **Or auto-compile from source:** If Visual Studio Build Tools (`cl.exe` + Windows SDK 10.0.20348+), `clang++`, or MinGW `g++` is in `PATH`, `sdm-lab-audio-mcp` compiles `native/windows_wasapi_tap.cpp` automatically on first use.
- **Virtual Loopback (optional):** Install [VB-Cable](https://vb-audio.com/Cable/) or VoiceMeeter for Software-in-the-Loop routing (WASAPI loopback works out-of-the-box without extra drivers!).
- **Host API priority:** `resolve_device_id()` automatically prefers `ASIO > Windows WASAPI > WDM-KS > Windows DirectSound > MME` when a USB DAC/ADC (e.g. `E1DA Cosmos ADC`) exposes multiple drivers.

---

## 2. Install the Project

### From Source (Recommended for Development)

```bash
git clone git@github.com:1orgar/sdm-lab-audio-mcp.git
cd sdm-lab-audio-mcp

# Create .venv (Python 3.12) and install runtime + dev dependencies
uv sync --python 3.12 --extra dev
```

### From GitHub Release Artifacts (Wheel + Optional Prebuilt Native Helpers)

Each tagged release (`v*`) publishes:
- Universal pure-Python wheel (`sdm_lab_audio_mcp-0.5.0-py3-none-any.whl`, bundling both `macos_coreaudio_tap.swift` and `windows_wasapi_tap.cpp`)
- Source tarball (`.tar.gz`)
- Prebuilt **macOS Universal2 (`arm64` + Intel `x86_64`)** CoreAudio tap helper (`*-macos-universal2-tap-helper.tar.gz`)
- Prebuilt **Windows `x64`** WASAPI Device & Process Loopback helper (`*-windows-x64-tap-helper.zip`)
- Unified `SHA256SUMS.txt`

```bash
# macOS / Linux
uv pip install https://github.com/1orgar/sdm-lab-audio-mcp/releases/latest/download/sdm_lab_audio_mcp-0.5.0-py3-none-any.whl
# Optional (macOS arm64 or Intel x86_64):
export SDM_LAB_TAP_HELPER_BIN=/path/to/macos_coreaudio_tap
```

```powershell
# Windows PowerShell
uv pip install https://github.com/1orgar/sdm-lab-audio-mcp/releases/latest/download/sdm_lab_audio_mcp-0.5.0-py3-none-any.whl
# Optional: point to extracted windows_wasapi_tap.exe
$env:SDM_LAB_WINDOWS_TAP_BIN = "C:\tools\sdm-lab-audio\windows_wasapi_tap.exe"
```

Verify the installation and test suite:

```bash
uv run ruff check src tests examples
uv run pytest -v
```

Verify cross-platform probe discovery:

```bash
uv run python -c "
from sdm_lab_audio_mcp.server import create_server
mcp, _ = create_server()
res = mcp._tool_manager._tools['discover_probe_targets'].fn()
m = res.metrics
print('Platform:', m['platform'], m['arch'], '| native_tap_backend:', m['native_tap_backend'])
print('Tappable output devices:', len(m['tappable_output_devices']), '| active processes:', len(m['active_audio_processes']))
"
```

---

## 3. OS-Specific Permissions & Audio Routing Setup

### A. macOS CoreAudio Process & Device Taps (`process_tap` / `device_tap` / `coreaudio_*`)
- On the first active CoreAudio tap capture, macOS prompts for **System Audio Recording Only** permission for your host app (Terminal, iTerm2, Antigravity, or Claude Desktop).
- Grant access under **System Settings -> Privacy & Security -> Screen & System Audio Recording -> System Audio Recording Only**, then restart the host app.
- **Exclusive Hog / Non-Mixable Integer Mode note:** When a Hi-Res DAC player locks a USB DAC in `kAudioDevicePropertyHogMode` and switches its stream to `kAudioFormatFlagIsNonMixable` (`Integer S32_LE`), `coreaudiod` bypasses the system Float32 mixer. `discover_probe_targets()` explicitly reports `hog_pid`, `is_non_mixable: true`, and `tap_capable: false`. For bypassed HAL DMA streams, tap upstream DSP stages via `dsp_tap_shm` / `dsp_tap_pipe` / `dsp_tap_file` or capture the physical DAC analog output via `e1da_adc`.

### B. Virtual Loopback (`audio_input` / `coreaudio_input` / `loopback`)
- **macOS:** `brew install blackhole-2ch`
- **Linux:** PipeWire virtual monitor sinks work natively (`pipewire_tap` / `device_tap`), or load ALSA `sudo modprobe snd-aloop`.
- **Windows:** WASAPI loopback (`wasapi_loopback` / `device_tap`) works without virtual drivers; optionally install VB-Cable (`CABLE Output`) for Software-in-the-Loop stimulus + capture.

### C. Hardware-in-the-Loop (`e1da_adc` — E1DA Cosmos ADC / ADCiso / ADC DM)
1. Connect the E1DA Cosmos ADC via USB and set its DIP-switch / Cosmos Tweak input sensitivity (`1.7` / `2.7` / `3.5` / `4.5` / `6.7` / `10 Vrms`) to provide `~1-3 dB` of headroom above your DAC's `0 dBFS` output.
2. Select `e1da_cosmos_192k`, `e1da_cosmos_384k`, or `e1da_live_tracks` via `set_profile`, or attach it as a probe (`source_type="e1da_adc"`, `stage="hardware_adc"`).
3. Run `calibrate_gain(target_dbfs=-1.0)` with a `-1 dBFS` reference tone to verify zero clipping and record the calibration offset.

### D. Internal DSP Stage Probes via Lock-Free Shared Memory (`dsp_tap_shm`)
For zero-copy, zero-syscall real-time probing of internal DSP stages (up to `768 kHz x 2 ch x FP64` across 6+ stages simultaneously), use the aligned **64-byte `SDMP v1` header**. The generated C/C++ header (`export_sdmp_header_template(language="c")`) automatically compiles for **both POSIX (`shm_open` / `mmap` / `<stdatomic.h>` on macOS & Linux) and Windows (`CreateFileMappingA` / `MapViewOfFile` / `InterlockedExchange64`)**!

Attach from MCP with:
```json
{
  "probe_id": "dsp_upols_768k",
  "source_type": "dsp_tap_shm",
  "stage": "dsp_stage",
  "order": 20,
  "endpoint": "shm:///sdm_probe_upols"
}
```
For stream-based pipes across all OSes (including Windows), use `dsp_tap_pipe` with `tcp://127.0.0.1:9001` or `udp://127.0.0.1:9001` (POSIX Named FIFOs and `unix://` sockets are also supported on macOS & Linux).

### E. Networked Stream & Remote ALSA Renderer Probes (`http_stream`, `sdm_ctl_remote`)
To verify Ethernet audio pipelines (`SDM-Link` / `UPnP` / `sdm-ctl`):
- **`http_stream`:** Point `endpoint` to any HTTP audio stream (`http://<host>:<port>/stream.wav`, `.flac`, `.dsf`, `.dff`, or raw PCM/DoP).
- **`sdm_ctl_remote`:** Point `endpoint` to `http://<streamer_ip>` (queries `GET /api/v1/status` for ALSA `hw_params` — `rate`, `format`, `access`, `xruns`, `dop_active` — plus optional `/api/v1/capture` ring audio, automatically flagging ALSA sample-rate mismatches and xruns).

---

## 4. Connect to MCP Clients

### Option A: Antigravity (Global Plugin)
Create `~/.gemini/config/plugins/sdm-lab-audio/` with `plugin.json` and `mcp_config.json`:

**macOS / Linux `mcp_config.json`:**
```json
{
  "mcpServers": {
    "sdm-lab-audio": {
      "command": "/ABSOLUTE/PATH/TO/sdm-lab-audio-mcp/.venv/bin/sdm-lab-audio-mcp",
      "args": [],
      "env": {
        "SDM_LAB_PROFILES_PATH": "/ABSOLUTE/PATH/TO/sdm-lab-audio-mcp/config/profiles.example.json",
        "SDM_LAB_ARTIFACT_DIR": "/ABSOLUTE/PATH/TO/sdm-lab-audio-mcp/artifacts",
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
      }
    }
  }
}
```

**Windows `mcp_config.json`:**
```json
{
  "mcpServers": {
    "sdm-lab-audio": {
      "command": "C:\\ABSOLUTE\\PATH\\TO\\sdm-lab-audio-mcp\\.venv\\Scripts\\sdm-lab-audio-mcp.exe",
      "args": [],
      "env": {
        "SDM_LAB_PROFILES_PATH": "C:\\ABSOLUTE\\PATH\\TO\\sdm-lab-audio-mcp\\config\\profiles.example.json",
        "SDM_LAB_ARTIFACT_DIR": "C:\\ABSOLUTE\\PATH\\TO\\sdm-lab-audio-mcp\\artifacts",
        "SDM_LAB_WINDOWS_TAP_BIN": "C:\\ABSOLUTE\\PATH\\TO\\windows_wasapi_tap.exe",
        "PYTHONUTF8": "1"
      }
    }
  }
}
```
Restart Antigravity so the plugin and all 37 tools are registered.

### Option B: Claude Desktop / Generic MCP Stdio Client
Add the same `mcpServers.sdm-lab-audio` entry into your client's `mcp_config.json` (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS, `%APPDATA%\Claude\claude_desktop_config.json` on Windows) using the absolute path to `.venv/bin/sdm-lab-audio-mcp` (or `.venv\Scripts\sdm-lab-audio-mcp.exe`).

---

## 5. Verify MCP Stdio Handshake

```bash
uv run python -c "
import json, platform, subprocess
exe = '.venv/Scripts/sdm-lab-audio-mcp.exe' if platform.system() == 'Windows' else '.venv/bin/sdm-lab-audio-mcp'
p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdin.write(json.dumps({'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2024-11-05','capabilities':{},'clientInfo':{'name':'check','version':'1'}}})+'\n')
p.stdin.flush()
print('INIT:', json.loads(p.stdout.readline())['result']['serverInfo'])
p.stdin.write(json.dumps({'jsonrpc':'2.0','method':'notifications/initialized'})+'\n')
p.stdin.write(json.dumps({'jsonrpc':'2.0','id':2,'method':'tools/list','params':{}})+'\n')
p.stdin.flush()
tools = [t['name'] for t in json.loads(p.stdout.readline())['result']['tools']]
print(f'TOOLS ({len(tools)}):', tools)
p.terminate(); p.wait(timeout=5)
"
```

Expected output: `TOOLS (37)` listing all device, capture, probe, spectrogram, time-frequency matrix, stimulus, dynamics, bit-audit, filter passport, batch suite, plot, and DSP analysis tools.
