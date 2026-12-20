# SDM Lab Audio MCP (`sdm-lab-audio-mcp`)

[![Website](https://img.shields.io/badge/website-sdm--lab.org-0b7285)](https://sdm-lab.org)
[![CI](https://github.com/1orgar/sdm-lab-audio-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/1orgar/sdm-lab-audio-mcp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.3.1-2f9e44)](https://github.com/1orgar/sdm-lab-audio-mcp/releases/tag/v0.3.1)

Part of **[SDM Lab](https://sdm-lab.org)** — a universal **Model Context Protocol (MCP)** server for automated audio & DSP testing, multi-point signal-chain probing, and high-dynamic-range visualization on macOS.

Built for software-in-the-loop (SiL), hardware-in-the-loop (HiL), and live playback testing across arbitrary audio pipelines (`44.1 kHz .. 768 kHz`, `DoP 0x05/0xFA`, `DSD64..DSD512`, `Exclusive Hog Mode`, `BlackHole`, and `E1DA Cosmos ADC`).

---

## Core Verification Capabilities

| # | Domain | Capabilities & MCP Tools |
| :-: | :--- | :--- |
| **1** | **Signal Derivatives, Glitches & Clipping** | 1st/2nd-order derivative peaks (`max_abs_d1`, `max_abs_d2`), single-sample click detection (`|d2|` + local MAD), AR(4) phase-discontinuity classifier, 4 Hz Butterworth plateau `dc_jump` detector (immune to heavy sub-bass), hard digital clipping (`≥3` consecutive full-scale samples or `>1.0001` float overshoot), mid-stream mute dropouts, inter-track clicks, and `±5 ms` zoom oscillogram cards (`detect_glitches`). |
| **2** | **Logarithmic Sweep Frequency Response** | Farina regularized sweep deconvolution (immune to harmonic distortion precursors & arbitrary FIR latency), returning an exact deviation array at custom frequency checkpoints (e.g. `-0.1 dB @ 20 kHz`, ultrasonic roll-off at `40 / 80 / 160 kHz`), passband ripple, `-3 dB` corner, impulse latency, and Bode + IR PNG (`measure_frequency_response`). |
| **3** | **Intermodulation Distortion (IMD)** | Twin-tone **CCIF** (`19 + 20 kHz`: `d2 = 1 kHz`, `d3 = 18 / 21 kHz`) and **SMPTE** (`60 Hz + 7 kHz`, 4:1 sidebands) with BH7 windowing for asynchronous clocks + zoomed IMD spectrum PNG (`run_imd`, `render_analysis_dashboard`). |
| **4** | **Spur Search & SDM Modulator Analysis** | Non-harmonic spur finder (`idle_tone`, `hf_needle`, `mains_hum`) with adaptive Rayleigh CFAR floor, multi-band ultrasonic noise-shaping profile (`20–40`, `40–80`, `80–160 kHz` + DSD bands up to Nyquist), shaping slope (`dB/oct`), and wideband SDM dashboard (`measure_modulator`, `render_thd_plot`). |
| **5** | **44.1 / 48 kHz Clock-Grid & Aliasing Check** | Sub-bin frequency estimation (`ppm` & `cents` error), automatic diagnosis of `44.1 ↔ 48 kHz` (`+8.844%` / `-8.125%`) and octave (`2x`/`0.5x`) mismatches, plus mirror/imaging suppression checks around `fs_src ± f` (`verify_grid`). |
| **6** | **Hardware Microglitch & Live Track Monitoring** | Live `Music.app` & CoreAudio session monitoring, energy + event segmentation (including gapless track transitions and live SR switches), ITU-R BS.1770 4× oversampled True Peak (`dBTP`) & inter-sample over detection, crest factor, spectral tilt, `audible_null_depth_db` (`20 Hz – 20 kHz` Null-Test), and hardware-synced `mHostTime` multi-tap capture (`start_probe_session`, `compare_probes`, `analyze_track_session`). |

---

## Universal Multi-Probe ("Tap") Architecture

Attach named probes (`attach_probe` or atomic batch `configure_probe_chain`) at any stage along an audio chain:

| `source_type` | Tap Point | Transport / Mechanism |
| :--- | :--- | :--- |
| `coreaudio_process_tap` | Specific macOS application CoreAudio output (`bundle_id` / `pid`) | Native macOS 14.2+/15+ `CATapDescription` (optional device stream + clock anchor) |
| `coreaudio_device_tap` | Output stream of any mixable CoreAudio output device (virtual interfaces & DACs by `UID` or name) | Native `CATapDescription` with pre-flight `Exclusive Hog` / `Non-Mixable` detection |
| `coreaudio_global_tap` | Global macOS CoreAudio system output mix | Native global tap |
| `coreaudio_input` | Any CoreAudio input or virtual loopback (`BlackHole 2ch`, audio interfaces) | PortAudio (`sounddevice`) |
| `e1da_adc` | Hardware-in-the-Loop analog ADC (`E1DA Cosmos ADC` / `ADCiso` / `ADC DM`) | PortAudio (`sounddevice`) with Vrms & gain calibration |
| `dsp_tap_shm` | Internal DSP chain stage in real time with zero syscalls in RT audio threads | Lock-free POSIX Shared Memory Ring (`shm:///sdm_probe_<name>`, 64-byte `SDMP v1` header) |
| `dsp_tap_pipe` | Internal DSP stage live stream | Named FIFO, `unix://` socket, or `udp://host:port` (raw PCM / `DoP` / `DSD_U32`) |
| `dsp_tap_file` | DSP stage dump file | `.wav`/`.flac` (auto-unpacks `DoP 0x05/0xFA`), `.dsf`, `.dff`, `.npy`, raw `.f32`/`.f64`/`.s32`/`.s16` |

- **Hardware-Synchronized Multi-Tap (`capture-multi`):** Capturing `≥ 2` CoreAudio taps concurrently runs inside a single native Swift process (`native/macos_coreaudio_tap.swift`) using lock-free SPSC disk streaming and `mHostTime` leading-frame trimming (`< 1` sample inter-probe skew).
- **Zero Raw Arrays in LLM Context:** Every tool returns the unified Pydantic `LabResponse` contract containing only compact scalar/band metrics, top-N prioritized anomalies, and on-disk artifact paths (`WAV`, `PNG`, `JSON`, optional `NPY`/`NPZ`).

---

## Visual Examples

All generated PNG charts include an automatic footer signature (`sdm-lab-audio-mcp · <tool_name>`) and embedded PNG `Software` metadata. Regenerate all showcase outputs anytime with `uv run python examples/generate_examples.py`.

### Multi-Probe Chain Spectrograms (48 kHz -> DSP Filter -> 192 kHz SDM)
![Multi-Probe Chain Spectrograms](./examples/output/01_multi_probe_chain_spectrograms.png)

### 3-Panel THD, Harmonics & Cumulative Integrated Noise
![THD Harmonics Analysis](./examples/output/02_thd_harmonics_analysis.png)

### 3D Waterfall Spectrogram
![3D Waterfall Spectrogram](./examples/output/03_3d_waterfall_spectrogram.png)

### Log-Sweep Frequency Response (Checkpoints at 20 / 40 / 80 kHz + Deconvolved IR)
![Log-Sweep Frequency Response](./examples/output/04_frequency_response_bode.png)

### Multi-Stage 1D Welch PSD Overlay + Passband Flatness Inset
![1D Welch PSD Overlay](./examples/output/05_spectrum_overlay_welch.png)

### Glitch Zoom Oscillogram Cards (±5 ms L/R + |d²x/dt²|)
![Glitch Zoom Cards](./examples/output/06_glitch_zoom_cards.png)

---

## Quick Start

See [INSTALL.md](./INSTALL.md) for the complete macOS installation, permissions, hardware routing, and POSIX SHM integration guide.

```bash
git clone git@github.com:1orgar/sdm-lab-audio-mcp.git
cd sdm-lab-audio-mcp
uv sync --python 3.12 --extra dev
uv run pytest -v
```

Run the MCP server over `stdio`:

```bash
uv run sdm-lab-audio-mcp
```

### MCP Client Configuration (`mcp_config.json`)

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

---

## MCP Tool Catalog (29 Tools)

### Multi-Probe & Signal-Chain Tools
- `discover_probe_targets` — Enumerate CoreAudio input/output devices (with UIDs, `hog_pid`, `is_non_mixable`, `tap_capable`, `stream_format_summary`), active audio processes, and attached probes.
- `attach_probe` / `detach_probe` / `list_probes` — Manage individual named probes ordered along the chain.
- `configure_probe_chain` — Atomically replace or update an entire multi-probe topology in one call.
- `capture_probes` — Concurrent capture across attached probes (with `mHostTime` multi-tap alignment) + individual & stacked chain spectrograms.
- `start_probe_session` / `stop_probe_session` — Multi-probe continuous background recording + `CoreAudioWatcher` event log + track analysis & spectrograms.
- `compare_probes` — Sub-sample auto-alignment, `20 Hz – 20 kHz` Null-Test (`audible_null_depth_db`), SR-scaled Welch FR delta, full-Nyquist OOB breakdown, polarity check, and aligned difference spectrogram.

### Spectrogram & Diagnostic Visualization Tools
- `capture_spectrogram` — 2D BH7/Kaiser/Hann spectrogram (`log`/`linear`, `[start_s, end_s]` slicing, `db_range_min="auto"` down to `-220 dBFS`, NFFT/SR-invariant `integrated_dbfs` & `psd_dbfs_per_rt_hz`, optional `.npz`).
- `render_chain_spectrograms` — Aligned stacked chain spectrograms (`start_s`/`end_s`, `auto_align=True`).
- `render_spectrum_overlay` — Multi-probe 1D Welch PSD overlay (`dBFS/√Hz` or `dBFS`, `NFFT` up to `262144`) + `0–22 kHz` passband flatness inset.
- `render_thd_plot` — 3-panel THD spectrum (`H1..H10`), harmonic bar chart + scorecard, and cumulative integrated noise RMS.
- `render_3d_spectrogram` — 3D surface/waterfall spectrogram (`Time × Freq × dBFS`, customizable `elev`/`azim`).
- `render_analysis_dashboard` — Engineering dashboards: `full_dashboard`, `waveform_dynamics`, `phase_lissajous`, `imd_plot`, `modulator_dashboard`.

### Measurement, Capture & Device Tools
- `measure_sine` (`render_plot=True`) — THD, THD+N, SNR, SINAD, ENOB, H2..H10, spurs, OOB noise.
- `measure_modulator` (`render_plot=True`) — SDM in-band SINAD/ENOB, ultrasonic noise-shaping slope & idle tones.
- `measure_frequency_response` (`render_plot=True`) — Logarithmic sweep Farina deconvolution & checkpoint FR deviation array.
- `run_imd` (`render_plot=True`) — CCIF (`19+20 kHz`) and SMPTE (`60 Hz + 7 kHz`) IMD.
- `verify_grid` — 44.1 / 48 kHz clock-grid pitch shift (`ppm`/`cents`) and aliasing/imaging check.
- `detect_glitches` (`render_glitch_cards=True`) — Clicks, AR(4) phase discontinuities, 4 Hz Butterworth DC plateau jumps, mute dropouts, inter-track clicks, hard clipping, derivative peaks, and `±5 ms` zoom cards.
- `analyze_track_session` — Live-track segmentation, 4× True Peak (`dBTP`), crest factor, silence ratio, spectral tilt, and boundary glitch tagging.
- `list_audio_devices`, `set_profile`, `get_adc_status`, `calibrate_gain`, `capture_buffer`, `start_session`, `stop_session`.

---

## Documentation & Testing

- [SDM Lab Website](https://sdm-lab.org) — Project home & audio DSP lab documentation.
- [INSTALL.md](./INSTALL.md) — Step-by-step installation, macOS permissions, hardware setup, and POSIX SHM C/Swift header specification.
- [SPEC.md](./SPEC.md) — Full architectural specification, `LabResponse` contract, and DSP methodology.
- [examples/README.md](./examples/README.md) — Offline runnable workflow scripts and visual gallery.

```bash
uv run ruff check src tests
uv run pytest -v
```
