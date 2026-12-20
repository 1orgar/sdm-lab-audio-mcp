# SDM Lab Audio MCP — Technical Specification (`v0.3.0`)

`sdm-lab-audio-mcp` ([sdm-lab.org](https://sdm-lab.org)) is a standalone macOS Model Context Protocol (MCP) server for automated audio & DSP pipeline verification across software loopback, native CoreAudio taps, internal DSP shared-memory/pipe/file taps, and high-resolution Hardware-in-the-Loop ADCs (`E1DA Cosmos ADC` / `ADCiso` / `ADC DM`).

---

## 1. Architectural Principles

1. **Unified Response Contract (`LabResponse`):**
   Every tool returns a validated Pydantic v2 JSON payload with consistent top-level keys:
   `status` (`ok | warn | fail | error`), `profile`, `backend` (`loopback | e1da | coreaudio_tap | dsp_tap | multi_probe`), `sample_rate`, `source_mode` (`synthetic | music_app_live`), `metrics`, `anomalies`, `artifact_path`, `artifacts`, `error`, `timestamp_utc`.
2. **Zero Raw Buffers in LLM Context:**
   A strict Pydantic validator rejects `np.ndarray` objects and numeric sequences longer than 64 entries inside `metrics`. Raw captures and 2D STFT grids are persisted on disk (`WAV`, `PNG`, `JSON`, optional `NPY`/`NPZ`); only compact scalar/band summaries and top-25 severity-ranked anomalies are returned to the LLM.
3. **Asynchronous Clock Resilience (`DAC -> ADC`):**
   Spectral analysis uses exact 7-term Blackman-Harris windowing (`< -180 dB` sidelobes), Parseval-calibrated mean-square bin power, log-parabolic sub-bin peak interpolation, and main-lobe energy integration so non-coherent clock ratios produce accurate THD, SINAD, ENOB, and IMD measurements.
4. **Universal Multi-Point Probing (`ProbeRegistry`):**
   Eight source types (`coreaudio_process_tap`, `coreaudio_device_tap`, `coreaudio_global_tap`, `coreaudio_input`, `e1da_adc`, `dsp_tap_shm`, `dsp_tap_pipe`, `dsp_tap_file`) can be attached in signal-chain order (`order`) and captured simultaneously.
5. **High-Sample-Rate & DSD Native Support:**
   Full precision up to `768 kHz` PCM (`384 kHz` Nyquist) plus automatic `DoP` (`0x05 / 0xFA`) unpacking (`sr_dsd = sr_pcm * 16`), Sony `.dsf`, Philips `.dff` (DSDIFF), and raw `dsd_u32_be` / `dsd_u32_le`.
6. **Tool-Signed Visual Diagnostics:**
   Every PNG figure rendered by the server is stamped with a dedicated bottom footer (`sdm-lab-audio-mcp · <tool_name> | <UTC>`) and embedded PNG `Software` metadata (`sdm-lab-audio-mcp (<tool_name>)`).

---

## 2. Project Layout

```text
sdm-lab-audio-mcp/
├── pyproject.toml
├── README.md
├── INSTALL.md
├── SPEC.md
├── config/
│   └── profiles.example.json
├── native/
│   └── macos_coreaudio_tap.swift         # Native macOS 14.2+/15+ CoreAudio HAL/Tap CLI (list, capture, capture-multi)
├── examples/
│   ├── README.md
│   ├── generate_examples.py              # Reproducible visual gallery generator
│   ├── 01_multi_probe_chain_workflow.py
│   ├── 02_shm_dsp_producer_demo.py
│   ├── 03_dsp_verification_suite.py
│   └── output/                           # Committed example PNG plots & sample_metrics.json
├── src/sdm_lab_audio_mcp/
│   ├── __init__.py
│   ├── server.py                         # MCP stdio entrypoint (mcp 2.x MCPServer & 1.x FastMCP compatible)
│   ├── models.py                         # Pydantic schemas & anti-raw-array validators
│   ├── audio/
│   │   ├── devices.py                    # CoreAudio / PortAudio enumeration & capability checks
│   │   ├── macos_tap.py                  # Python bridge for native/macos_coreaudio_tap.swift
│   │   ├── dsd.py                        # DoP 0x05/0xFA auto-unpack, .dsf, .dff, DSD_U32_BE/LE
│   │   ├── probes.py                     # 8-source probe engine, 64-byte SDMP v1 SHM ring, MultiProbeSession
│   │   ├── capture.py                    # Loopback/E1DA backends, artifact persistence, LabState
│   │   ├── generator.py                  # Double-precision sine, 997Hz, CCIF, SMPTE, log-sweep, multitone
│   │   └── coreaudio_watch.py            # Non-blocking CoreAudio SR & Music.app state watcher
│   ├── dsp/
│   │   ├── windowing.py                  # BH7, Kaiser, Hann, Parseval rFFT, sub-bin peak interpolation
│   │   ├── metrics.py                    # THD, THD+N, SNR, SINAD, ENOB, SDM OOB shaping, CCIF/SMPTE IMD
│   │   ├── freq_response.py              # Farina log-sweep deconvolution & checkpoint FR deviation array
│   │   ├── spurs.py                      # Non-harmonic spur finder with adaptive Rayleigh CFAR floor
│   │   ├── glitches.py                   # |d1|/|d2| clicks, AR(4) phase breaks, 4 Hz LPF DC plateau, mute, hard clip
│   │   ├── grid_check.py                 # 44.1/48 kHz grid ratio & aliasing/imaging verification
│   │   ├── track_monitor.py              # Live track segmentation, 4× True Peak (dBTP), crest, silence, tilt
│   │   ├── probe_compare.py              # Sub-sample auto-alignment, 20Hz–20kHz Null-Test, Welch FR, full OOB
│   │   ├── spectrogram.py                # NFFT/SR-invariant STFT (floor -300 dBFS), 2D/chain/diff PNG renderer
│   │   └── plots.py                      # THD plot, 3D waterfall, 1D Welch overlay, Bode FR, glitch cards, dashboards
│   └── tools/
│       ├── device_tools.py               # list_audio_devices, set_profile, get_adc_status, calibrate_gain
│       ├── capture_tools.py              # capture_buffer, detect_glitches, start_session, stop_session
│       ├── analysis_tools.py             # measure_sine, measure_modulator, measure_frequency_response, verify_grid, run_imd, analyze_track_session
│       ├── probe_tools.py                # discover_probe_targets, attach_probe, configure_probe_chain, detach_probe, list_probes, capture_probes, start_probe_session, stop_probe_session, compare_probes
│       └── spectrogram_tools.py          # capture_spectrogram, render_chain_spectrograms, render_spectrum_overlay, render_thd_plot, render_3d_spectrogram, render_analysis_dashboard
└── tests/
    ├── test_dsp_synthetic.py
    ├── test_track_monitor_synthetic.py
    ├── test_models_contract.py
    └── test_probes_and_spectrograms.py
```

---

## 3. Native macOS CoreAudio Tap Helper (`native/macos_coreaudio_tap.swift`)

- **`list`:** Queries CoreAudio HAL devices (`object_id`, `uid`, `name`, `nominal_sample_rate`, `input_channels`, `output_channels`, `output_streams`, `transport_type`, `hog_pid`, `is_alive`, `is_running`, `is_non_mixable`, `stream_format_summary`, `tap_capable`) and active CoreAudio client processes (`object_id`, `pid`, `bundle_id`, `is_running_output`).
- **`capture`:**
  - Pre-flight check rejects `Exclusive Hog` / `Non-Mixable Integer` targets immediately with actionable guidance.
  - Supports stream-scoped process taps with `kAudioAggregateDeviceClockDeviceKey` + `SubDeviceList` clock anchor.
  - Real-time `IOProc` writes into a pre-allocated lock-free SPSC ring (`Synchronization.Atomic`) drained by a background disk thread directly into a streaming `Float32` WAV writer (zero locks, zero allocations in RT callback).
  - Subscribes to `kAudioTapPropertyFormat` / `kAudioDevicePropertyNominalSampleRate` to segment live SR switches (`44.1 ↔ 96 kHz`) cleanly into `segments[]`.
- **`capture-multi`:** Launches `≥ 2` taps in a single process, records `inInputTime->mHostTime` (nanoseconds) on each tap's first callback, and trims leading frames to `max(first_host_time_ns)` for `< 1` sample cross-probe hardware alignment.

---

## 4. DSP Measurement & Detection Contracts

- **Hard Digital Clipping (`detect_digital_clipping`):** Flags `clip` (`critical`) strictly on runs of `≥ 3` consecutive samples with `|x| >= 0.999969` (`-0.00027 dBFS`) or float-domain overshoots `|x| > 1.0001`. Legal `-0.005 dBFS` masters produce `0` false clips (inter-sample overs are tracked separately via 4× polyphase `compute_true_peak_dbtp` as `inter_sample_over`).
- **DC Plateau Jump (`detect_glitches`):** Decimates to `~2.4 kHz`, filters via zero-phase 4th-order Butterworth LPF (`fc = 4.0 Hz`, `> 85 dB` rejection at `46.88 Hz`), and triggers only when `|med_right - med_left| >= dc_jump_threshold` AND `max(mad_left, mad_right) < 0.35 * delta` over `[-250..-25 ms]` vs `[+25..+250 ms]` plateaus.
- **NFFT/SR-Invariant Spectrogram Band Energy:** `integrated_dbfs = 10 * log10(mean_t(sum_{f in band}(0.5 * mag_lin^2) / ENBW_bins))`, `psd_dbfs_per_rt_hz = integrated_dbfs - 10 * log10(band_width_hz)`, log floor `-300 dBFS` (`1e-15`), `db_range_min="auto"` down to `-220 dBFS`.
- **Stage Comparison & Null-Test (`compare_probes`):** Welch `nperseg` scales with SR (`65536` at `768 kHz` for `~11.7 Hz` resolution), full OOB extends to `0.98 * Nyquist` with sub-band breakdown (`22–48k`, `48–96k`, `96–192k`, `192–384k`, `384k+`), sub-sample FFT fractional delay alignment computes `audible_null_depth_db` (`20 Hz – 20 kHz`, `< -120 dB` on ideal `48 → 768 kHz` FIR-delayed pairs).
- **Logarithmic Sweep FR (`measure_frequency_response`):** Farina regularized deconvolution separates harmonic precursors to negative lags, gates the linear IR, and evaluates checkpoint deviations (`20 Hz .. 160+ kHz`) normalized to `ref_freq_hz` (`1000 Hz`).

---

## 5. Lock-Free POSIX Shared Memory Ring Contract (`dsp_tap_shm`)

Segment name: `shm:///sdm_probe_<name>`. Little-endian 64-byte header followed by interleaved frame ring:

| Offset | Size | Field | Description |
| :-: | :-: | :--- | :--- |
| `0` | 4 | `magic` (`uint32`) | `0x53444D50` (`'SDMP'`) |
| `4` | 4 | `version` (`uint32`) | `1` |
| `8` | 4 | `sample_rate` (`uint32`) | Nominal sample rate in Hz |
| `12` | 2 | `channels` (`uint16`) | Channel count |
| `14` | 2 | `dtype_code` (`uint16`) | `1=f32`, `2=f64`, `3=s32`, `4=dop32`, `5=dsd_u32` |
| `16` | 8 | `capacity_frames` (`uint64`) | Ring capacity in frames |
| `24` | 8 | `write_frame_cursor` (`uint64`) | Monotonically increasing written frames (atomic release) |
| `32` | 8 | `stream_generation` (`uint64`) | Incremented on stream reset / SR change |
| `40` | 24 | `reserved` | Zero-padded to 64 bytes |
