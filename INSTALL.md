# Installation & Setup Guide

This guide walks through installing **`sdm-lab-audio-mcp`** ([sdm-lab.org](https://sdm-lab.org)) on macOS, configuring native CoreAudio taps, virtual loopbacks, E1DA Cosmos ADC hardware, POSIX Shared Memory DSP taps, and connecting the server to MCP clients (Antigravity, Claude Desktop, or custom stdio hosts).

---

## 1. Prerequisites

- **OS:** macOS 15.0+ recommended (required for the lock-free SPSC native CoreAudio Process/Device Tap helper; offline file/pipe/SHM/PortAudio features work on macOS 13+ and Linux).
- **Xcode Command Line Tools (`swiftc`):** Needed to auto-compile `native/macos_coreaudio_tap.swift` on first use.
  ```bash
  xcode-select --install
  swiftc --version
  ```
- **Python 3.11+ & `uv`:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv --version
  ```
- **PortAudio (optional check):** The `sounddevice` wheel on macOS arm64 bundles PortAudio automatically. If running on custom Python builds, install via Homebrew: `brew install portaudio`.

---

## 2. Install the Project

### From Source (Recommended for Development)

```bash
git clone git@github.com:1orgar/sdm-lab-audio-mcp.git
cd sdm-lab-audio-mcp

# Create .venv (Python 3.12) and install runtime + dev dependencies
uv sync --python 3.12 --extra dev
```

### From GitHub Release Artifacts (Wheel + Optional Prebuilt macOS Tap Helper)

Each tagged release (`v*`) publishes a self-contained Python wheel (`.whl`, bundling `macos_coreaudio_tap.swift` and `profiles.example.json`), source tarball (`.tar.gz`), a prebuilt `macos-arm64` CoreAudio tap helper (`*-macos-arm64-tap-helper.tar.gz`), and `SHA256SUMS.txt` on the [Releases page](https://github.com/1orgar/sdm-lab-audio-mcp/releases):

```bash
uv pip install https://github.com/1orgar/sdm-lab-audio-mcp/releases/latest/download/sdm_lab_audio_mcp-0.4.0-py3-none-any.whl
# Optional: point to the prebuilt tap helper binary (otherwise compiled on first use into ~/.cache/sdm-lab-audio-mcp/)
export SDM_LAB_TAP_HELPER_BIN=/path/to/macos_coreaudio_tap
```

Verify the installation, native Swift CoreAudio helper build, and test suite:

```bash
# Run linter and all synthetic DSP / SHM / DoP / plot tests
uv run ruff check src tests
uv run pytest -v

# Verify native CoreAudio HAL discovery (auto-compiles native/.build/macos_coreaudio_tap)
uv run python -c "
from sdm_lab_audio_mcp.audio.macos_tap import discover_coreaudio_targets
res = discover_coreaudio_targets()
print('CoreAudio tap available:', res['available'], '| devices:', len(res['devices']))
for d in res['devices']:
    if d.output_channels > 0:
        print(f'  OUT: {d.name} | {d.stream_format_summary} | hog_pid={d.hog_pid} | tap_capable={d.tap_capable}')
"
```

---

## 3. macOS Permissions & Audio Routing Setup

### A. Native CoreAudio Process & Device Taps (`coreaudio_process_tap`, `coreaudio_device_tap`)
- On the first active CoreAudio tap capture, macOS prompts for **System Audio Recording Only** permission for your host app (Terminal, iTerm2, Antigravity, or Claude Desktop).
- Grant access under **System Settings → Privacy & Security → Screen & System Audio Recording → System Audio Recording Only**, then restart the host app.
- **Exclusive Hog / Non-Mixable Integer Mode note:** When a Hi-Res DAC player locks a USB DAC in `kAudioDevicePropertyHogMode` and switches its stream to `kAudioFormatFlagIsNonMixable` (`Integer S32_LE`), `coreaudiod` bypasses the system Float32 mixer. `discover_probe_targets()` explicitly reports `hog_pid`, `is_non_mixable: true`, and `tap_capable: false`. For bypassed HAL DMA streams, tap upstream DSP stages via `dsp_tap_shm` / `dsp_tap_pipe` / `dsp_tap_file` or capture the physical DAC analog output via `e1da_adc`.

### B. Virtual Loopback (`coreaudio_input` / `loopback`)
For fast Software-in-the-Loop stimulus playback + capture:
```bash
brew install blackhole-2ch
```
Then copy `config/profiles.example.json` to `config/profiles.json` and customize device names or sample rates as needed.

### C. Hardware-in-the-Loop (`e1da_adc` — E1DA Cosmos ADC / ADCiso / ADC DM)
1. Connect the E1DA Cosmos ADC via USB and set its DIP-switch / Cosmos Tweak input sensitivity (`1.7` / `2.7` / `3.5` / `4.5` / `6.7` / `10 Vrms`) to provide `~1–3 dB` of headroom above your DAC's `0 dBFS` output.
2. Select `e1da_cosmos_192k`, `e1da_cosmos_384k`, or `e1da_live_tracks` via `set_profile`, or attach it as a probe (`source_type="e1da_adc"`, `stage="hardware_adc"`).
3. Run `calibrate_gain(target_dbfs=-1.0)` with a `-1 dBFS` reference tone to verify zero clipping and record the calibration offset.

### D. Internal DSP Stage Probes via Lock-Free POSIX Shared Memory (`dsp_tap_shm`)
For zero-copy, zero-syscall real-time probing of internal DSP stages (even at `768 kHz × 2 ch × FP64` across 6+ stages simultaneously), write into a POSIX shared memory segment (`shm_open("/sdm_probe_<name>", ...)`) using the aligned **64-byte `SDMP v1` header**:

```c
#include <stdint.h>

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;               // 0x53444D50 ('SDMP')
    uint32_t version;             // 1
    uint32_t sample_rate;         // e.g. 48000, 192000, 768000
    uint16_t channels;            // e.g. 2
    uint16_t dtype_code;          // 1=f32, 2=f64, 3=s32, 4=dop32, 5=dsd_u32
    uint64_t capacity_frames;     // ring buffer length in frames
    _Atomic uint64_t write_frame_cursor; // monotonically increasing total frames written
    _Atomic uint64_t stream_generation;  // increment on format/SR reset
    uint8_t  reserved[24];        // zero-padded to 64 bytes total
} sdm_probe_shm_header_t;         // sizeof == 64, followed by interleaved frame ring
```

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
You can also generate complete, compile-ready C, Swift, or Rust writer headers directly from MCP via `export_sdmp_header_template(language="c"|"swift"|"rust", output_path=...)`.

### E. Networked Stream & Remote ALSA Renderer Probes (`http_stream`, `sdm_ctl_remote`)
To verify Mac-to-Linux Ethernet audio pipelines (`SDM-Link` / `UPnP` / `sdm-ctl`):
- **`http_stream`:** Point `endpoint` to any HTTP audio stream (`http://<host>:<port>/stream.wav`, `.flac`, `.dsf`, `.dff`, or raw PCM/DoP).
- **`sdm_ctl_remote`:** Point `endpoint` to `http://<streamer_ip>` (queries `GET /api/v1/status` for ALSA `hw_params` — `rate`, `format`, `access`, `xruns`, `dop_active` — plus optional `/api/v1/capture` ring audio, automatically flagging ALSA sample-rate mismatches and xruns).

---

## 4. Connect to MCP Clients

### Option A: Antigravity (Global Plugin)
Create `~/.gemini/config/plugins/sdm-lab-audio/` with `plugin.json` and `mcp_config.json`:

**`mcp_config.json`:**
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
Restart Antigravity so the plugin and all 37 tools are registered.

### Option B: Claude Desktop / Generic MCP Stdio Client
Add the same `mcpServers.sdm-lab-audio` entry into `~/Library/Application Support/Claude/claude_desktop_config.json` (or your client's `mcp_config.json`) using the absolute path to `.venv/bin/sdm-lab-audio-mcp` (recommended over bare `uv` because macOS GUI apps often do not inherit `~/.zshrc` `PATH`).

---

## 5. Verify MCP Stdio Handshake

```bash
.venv/bin/python -c "
import json, subprocess
p = subprocess.Popen(['.venv/bin/sdm-lab-audio-mcp'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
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
