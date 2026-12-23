# SDM Lab Audio MCP (`sdm-lab-audio-mcp`)

[![Website](https://img.shields.io/badge/website-sdm--lab.org-0b7285)](https://sdm-lab.org)
[![CI](https://github.com/1orgar/sdm-lab-audio-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/1orgar/sdm-lab-audio-mcp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.4.0-2f9e44)](https://github.com/1orgar/sdm-lab-audio-mcp/releases/tag/v0.4.0)

Part of **[SDM Lab](https://sdm-lab.org)** — a universal **Model Context Protocol (MCP)** server for automated audio & DSP verification, multi-point signal-chain probing, DSD bitstream auditing, and high-dynamic-range visualization on macOS.

Built for software-in-the-loop (SiL), hardware-in-the-loop (HiL), networked streamer diagnostics (`sdm-ctl` / UPnP HTTP), and live playback testing across arbitrary pipelines (`44.1 kHz .. 768 kHz`, `DoP 0x05/0xFA`, `DSD64..DSD512`, `Exclusive Hog Mode`, `BlackHole`, and `E1DA Cosmos ADC`).

---

## Core Verification Capabilities

| # | Domain | Capabilities & MCP Tools |
| :-: | :--- | :--- |
| **1** | **Signal Derivatives, Glitches, Clipping & DoP/DSD Integrity** | 1st/2nd-order derivative peaks (`max_abs_d1`, `max_abs_d2`), single-sample click detection (`|d2|` + local MAD), AR(4) phase-discontinuity classifier, 4 Hz Butterworth plateau `dc_jump` detector (edge-mean padded, immune to sub-bass), hard digital clipping (`≥3` full-scale or `>1.0001` float), mute dropouts, inter-track clicks, native `DoP` (`0x05 ↔ 0xFA` alternation break, `0x00000000` zero-word, `0x6969/0x9696/0xAAAA/0x5555` silence-pattern audit), and `35 kHz` (`>140 dB @ >70 kHz`) linear-phase FIR demodulation for `.dsf`/`.dff`/DoP glitch scans (`detect_glitches`). |
| **2** | **Cross-Rate Log-Sweep FR, Group Delay & RBJ EQ Verification** | Farina regularized sweep deconvolution supporting cross-sample-rate pairs (e.g., `48 kHz Ref → 768 kHz` or `DSD` DUT), group delay (`ms`/samples), custom frequency checkpoints (`20 / 40 / 80 / 160 kHz`), and analytical RBJ biquad (`expected_biquads`) / `target_curve_hz_db` verification (`max_target_error_db`, `status="ok"` for accurate RoomEQ/De-Esser targets) (`measure_frequency_response`). |
| **3** | **Intermodulation Distortion (IMD)** | Twin-tone **CCIF** (`19 + 20 kHz`: `d2 = 1 kHz`, `d3 = 18 / 21 kHz`) and **SMPTE** (`60 Hz + 7 kHz`, 4:1 sidebands) with BH7 windowing for asynchronous clocks + zoomed IMD spectrum PNG (`run_imd`, `render_analysis_dashboard`). |
| **4** | **Welch NTF-Detrended Spur Search & 1-Bit SDM Modulator Audit** | `≥16`-segment Welch PSD spur finder with local `log2(f)` NTF-slope detrending and `Q = f0 / BW_3dB ≥ 200` selectivity (zero false `hf_needle` alerts on steep 7th-order `42+ dB/oct` NTF slopes), plus genuine 1-bit DSD stability criteria (`max_identical_bit_run` rail-latch check, `max_modulation_index_64`, `transition_density`, `30 kHz` LPF `demodulated_true_peak_dbtp`) (`measure_modulator`, `render_thd_plot`). |
| **5** | **44.1 / 48 kHz Clock-Grid & Aliasing Check** | Sub-bin frequency estimation (`ppm` & `cents` error), automatic diagnosis of `44.1 ↔ 48 kHz` (`+8.844%` / `-8.125%`) and octave (`2x`/`0.5x`) mismatches, plus mirror/imaging suppression checks around `fs_src ± f` (`verify_grid`). |
| **6** | **LLM Tabular 2D Time-Frequency Vision & Live Transition Diagnostics** | Compact `T × B` JSON time-band matrices (`~2 KB`), fine-STFT (`2–6 ms`) transient burst auto-detector (`temporal_anomalies`), and `local_sinad_db` / `local_thd_db` ridge tracker (`query_time_frequency_matrix`), plus surgical live-toggle diagnostics (`gain_step_db`, `slew_rate_db_per_ms`, `phase_jump_deg`, `group_delay_jump_samples`, `zero_dropout_samples`, `hf_click_energy_dbfs`, per-interval SINAD) (`analyze_live_transitions`). |
| **7** | **Mastering Dynamics, Bit-Activity Audit, Filter Passports & Batch Suite** | Built-in stimulus synthesizer (`inter_sample_peak`, `clipped_master`, `dynamic_program_step`, `bandlimited_white_noise`, `dirac_impulse`, `multitone_32`), 32-bit PCM bit-activity & `20-bit R2R` / `Bit-Exact` verifier (`audit_pcm_bit_activity`), ITU-R BS.1770-4 LUFS/LRA + 16× True Peak + clipped plateau runs + input→output DRC/De-Esser trace (`measure_dynamics_lufs_isp`), Linear vs Minimum-Phase FIR pre-ringing/stopband passport (`measure_oversampler_filter`), and parallel `ProcessPoolExecutor` batch regression runner (`run_batch_dsp_suite`). |

---

## Universal Multi-Probe ("Tap") Architecture

Attach named probes (`attach_probe` or atomic batch `configure_probe_chain`) at any stage along local or networked audio chains:

| `source_type` | Tap Point | Transport / Mechanism |
| :--- | :--- | :--- |
| `coreaudio_process_tap` | Specific macOS application CoreAudio output (`bundle_id` / `pid`) | Native macOS 14.2+/15+ `CATapDescription` (optional device stream + clock anchor) |
| `coreaudio_device_tap` | Output stream of any mixable CoreAudio output device (`UID` or name) | Native `CATapDescription` with pre-flight `Exclusive Hog` / `Non-Mixable` detection |
| `coreaudio_global_tap` | Global macOS CoreAudio system output mix | Native global tap |
| `coreaudio_input` | Any CoreAudio input or virtual loopback (`BlackHole 2ch`, audio interfaces) | PortAudio (`sounddevice`) |
| `e1da_adc` | Hardware-in-the-Loop analog ADC (`E1DA Cosmos ADC` / `ADCiso` / `ADC DM`) | PortAudio (`sounddevice`) with Vrms & gain calibration |
| `dsp_tap_shm` | Internal DSP chain stage in real time with zero syscalls in RT audio threads | Lock-free POSIX Shared Memory Ring (`shm:///sdm_probe_<name>`, 64-byte `SDMP v1` header; export C/Swift/Rust templates via `export_sdmp_header_template`) |
| `dsp_tap_pipe` | Internal DSP stage live stream | Named FIFO, `unix://` socket, or `udp://host:port` (raw PCM / `DoP` / `DSD_U32`) |
| `dsp_tap_file` | DSP stage dump file | `.wav`/`.flac` (auto-unpacks `DoP 0x05/0xFA`), `.dsf`, `.dff`, `.npy`, raw `.f32`/`.f64`/`.s32`/`.s16` |
| `http_stream` | Networked HTTP / UPnP audio stream | `http://<host>:<port>/stream.wav\|.flac\|.dsf\|.dff` or raw PCM/DoP stream |
| `sdm_ctl_remote` | Remote Linux ALSA USB DAC renderer (`sdm-ctl`) | Queries `GET /api/v1/status` (`ALSA hw_params`: `rate`, `format`, `access`, `xruns`, `dop_active`) + optional ring capture stream with automatic rate-mismatch detection |

- **Hardware-Synchronized Multi-Tap (`capture-multi`):** Capturing `≥ 2` CoreAudio taps concurrently runs inside a single native Swift process (`native/macos_coreaudio_tap.swift`) using lock-free SPSC disk streaming and `mHostTime` leading-frame trimming (`< 1` sample inter-probe skew).
- **Zero Raw Arrays in LLM Context:** Every tool returns the unified Pydantic `LabResponse` contract containing only compact scalar/band metrics (`≤ 64` entries per sequence), top-25 prioritized anomalies, and on-disk artifact paths (`WAV`, `PNG`, `JSON`, optional `NPY`/`NPZ`).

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

See [INSTALL.md](./INSTALL.md) for the complete macOS installation, permissions, hardware routing, and POSIX SHM / network probe setup guide.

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

## MCP Tool Catalog (37 Tools)

### Multi-Probe, Network & SHM Tools
- `discover_probe_targets` — Enumerate CoreAudio input/output devices (UIDs, `hog_pid`, `is_non_mixable`, `tap_capable`, `stream_format_summary`), active audio processes, attached probes, and all 10 source types.
- `attach_probe` / `detach_probe` / `list_probes` — Manage individual named probes (`coreaudio_*`, `e1da_adc`, `dsp_tap_*`, `http_stream`, `sdm_ctl_remote`).
- `configure_probe_chain` — Atomically replace or update an entire multi-probe topology in one call.
- `capture_probes` — Concurrent capture across attached probes (with `mHostTime` alignment & remote ALSA `hw_params` audit) + individual & stacked chain spectrograms.
- `start_probe_session` / `stop_probe_session` — Multi-probe continuous background recording + `CoreAudioWatcher` event log + track analysis & spectrograms.
- `compare_probes` — Sub-sample auto-alignment, `20 Hz – 20 kHz` Null-Test (`audible_null_depth_db`), SR-scaled Welch FR delta, full-Nyquist OOB breakdown, polarity check, and aligned difference spectrogram.
- `export_sdmp_header_template` — Export compile-ready 64-byte `SDMP v1` lock-free POSIX SHM ring writer templates in C, Swift, or Rust.

### Spectrogram, Time-Frequency Matrix & Visualization Tools
- `query_time_frequency_matrix` — Compact `T × B` JSON time-band grid (`integrated_dbfs` / `psd_dbfs_per_rt_hz`), fine-STFT transient burst detector (`temporal_anomalies`), and `local_sinad_db` / `local_thd_db` ridge tracker.
- `capture_spectrogram` — 2D BH7/Kaiser/Hann spectrogram (`log`/`linear`, `[start_s, end_s]`, `db_range_min="auto"` down to `-220 dBFS`, optional `include_time_grid=True` & `.npz`).
- `render_chain_spectrograms` — Aligned stacked chain spectrograms (`start_s`/`end_s`, `auto_align=True`).
- `render_spectrum_overlay` — Multi-probe 1D Welch PSD overlay (`dBFS/√Hz` or `dBFS`, `NFFT` up to `262144`) + `0–22 kHz` passband flatness inset.
- `render_thd_plot` — 3-panel THD spectrum (`H1..H10`), harmonic bar chart + scorecard, and cumulative integrated noise RMS.
- `render_3d_spectrogram` — 3D surface/waterfall spectrogram (`Time × Freq × dBFS`, customizable `elev`/`azim`).
- `render_analysis_dashboard` — Engineering dashboards: `full_dashboard`, `waveform_dynamics`, `phase_lissajous`, `imd_plot`, `modulator_dashboard`.

### DSP Analysis, Mastering, Stimulus & Batch Regression Tools
- `measure_sine` (`render_plot=True`) — THD, THD+N, SNR, SINAD, ENOB, H2..H10, Welch log-f detrended spurs, OOB noise.
- `measure_modulator` (`render_plot=True`) — SDM in-band SINAD/ENOB, ultrasonic noise-shaping slope, 1-bit DSD stability criteria (`max_identical_bit_run`, `max_modulation_index_64`, `transition_density`, `demodulated_true_peak_dbtp`), and NTF-detrended idle tones.
- `measure_frequency_response` (`render_plot=True`) — Same-rate & cross-rate (`48k Ref → 768k/DSD DUT`) Farina sweep FR, group delay, checkpoint deviations, and analytical RBJ `expected_biquads` / `target_curve_hz_db` verification.
- `analyze_live_transitions` — Live toggle/preset-switch diagnostics around `transition_timestamps_s`: `gain_step_db`, `slew_rate_db_per_ms`, `phase_jump_deg`, `group_delay_jump_samples`, `zero_dropout_samples`, `dc_step_linear`, `peak_abs_d2`, `hf_click_energy_dbfs`, and per-interval `local_sinad_db`.
- `generate_reference_stimulus` — Write calibrated `.wav` stimuli (`float64`/`float32`/`pcm32`/`pcm24`/`pcm16`, `44.1–768 kHz`): `inter_sample_peak`, `clipped_master`, `dynamic_program_step`, `bandlimited_white_noise`, `dirac_impulse`, `multitone_32`, plus `sine`/`997hz`/`ccif`/`smpte`/`log_sweep`.
- `audit_pcm_bit_activity` — 32-bit integer PCM toggle/stuck-bit histogram, `20-bit R2R` LSB zero-mask verification, truncation detection, and `Bit-Exact Identity` (`first_diff_frame`, `max_ulp_diff`).
- `measure_dynamics_lufs_isp` — ITU-R BS.1770-4 LUFS/LRA, 16× Sinc True Peak (`dBTP`), clipped plateau run counts (`len_2`, `len_3_to_5`, `len_6_plus`), Crest/TT-DR score, and optional `(input_wav, output_wav)` DRC gain trace, attack/release times, & 5–10 kHz sibilance delta.
- `measure_oversampler_filter` — FIR/ASRC filter passport: Linear vs Minimum-Phase classification, pre-ringing energy ratio & duration, group delay mean/std, passband ripple, `-3 dB` corner, Nyquist attenuation, and stopband worst image rejection.
- `run_batch_dsp_suite` — Parallel `ProcessPoolExecutor` regression runner (up to 64 files per call) returning a compact summary table + full details only on failed items.
- `run_imd` (`render_plot=True`) — CCIF (`19+20 kHz`) and SMPTE (`60 Hz + 7 kHz`) IMD.
- `verify_grid` — 44.1 / 48 kHz clock-grid pitch shift (`ppm`/`cents`) and aliasing/imaging check.
- `detect_glitches` (`render_glitch_cards=True`) — PCM clicks, AR(4) phase discontinuities, 4 Hz LPF DC jumps, mute dropouts, hard clipping, plus native `DoP` container audit (`0x05/0xFA`, zero-words, silence patterns) and `35 kHz` FIR-demodulated DSD glitch scans.
- `analyze_track_session` — Live-track segmentation, 4× True Peak (`dBTP`), crest factor, silence ratio, spectral tilt, and boundary glitch tagging.
- `list_audio_devices`, `set_profile`, `get_adc_status`, `calibrate_gain`, `capture_buffer`, `start_session`, `stop_session`.

---

## Documentation & Testing

- [SDM Lab Website](https://sdm-lab.org) — Project home & audio DSP lab documentation.
- [INSTALL.md](./INSTALL.md) — Step-by-step installation, macOS permissions, hardware setup, POSIX SHM, and network probe configuration.
- [SPEC.md](./SPEC.md) — Full architectural specification, `LabResponse` contract, and DSP methodology.
- [examples/README.md](./examples/README.md) — Offline runnable workflow scripts and visual gallery.

```bash
uv run ruff check src tests examples
uv run pytest -v
```
