# SDM Lab Audio MCP — Technical Specification (`v0.5.0`)

`sdm-lab-audio-mcp` ([sdm-lab.org](https://sdm-lab.org)) is a standalone cross-platform Model Context Protocol (MCP) server for automated audio & DSP pipeline verification across **macOS (Apple Silicon `arm64` & Intel `x86_64`)**, **Linux (PipeWire / PulseAudio / headless ALSA)**, and **Windows 10/11 (WASAPI / ASIO)** — spanning software loopback, native OS system/process audio taps, internal DSP shared-memory/pipe/file taps, networked `http_stream` / `sdm_ctl_remote` probes, and high-resolution Hardware-in-the-Loop ADCs (`E1DA Cosmos ADC` / `ADCiso` / `ADC DM`).

---

## 1. Architectural Principles

1. **Unified Response Contract (`LabResponse`):**
   Every tool returns a validated Pydantic v2 JSON payload with consistent top-level keys:
   `status` (`ok | warn | fail | error`), `profile`, `backend` (`loopback | e1da | coreaudio_tap | linux_tap | windows_tap | dsp_tap | network_probe | multi_probe`), `sample_rate`, `source_mode` (`synthetic | music_app_live`), `metrics`, `anomalies`, `artifact_path`, `artifacts`, `error`, `timestamp_utc`.
2. **Zero Raw Buffers in LLM Context:**
   A strict Pydantic validator rejects `np.ndarray` objects and numeric sequences longer than `64` entries inside `metrics`. Raw captures and full-resolution STFT grids are persisted on disk (`WAV`, `PNG`, `JSON`, optional `NPY`/`NPZ`); LLM-facing tables (`time_band_grid_dbfs`, `bit_toggle_probability`, `gain_reduction_trace_db`, `summary_table`) are strictly bounded `≤ 60` rows and accompanied by top-25 severity-ranked anomalies.
3. **Asynchronous Clock Resilience (`DAC -> ADC`):**
   Spectral analysis uses exact 7-term Blackman-Harris windowing (`< -180 dB` sidelobes), Parseval-calibrated mean-square bin power, log-parabolic sub-bin peak interpolation, and main-lobe energy integration so non-coherent clock ratios produce accurate THD, SINAD, ENOB, and IMD measurements.
4. **Universal Cross-Platform Multi-Point Probing (`ProbeRegistry`):**
   Nineteen source types — platform-neutral aliases (`audio_input`, `process_tap`, `device_tap`, `global_tap`), macOS native (`coreaudio_process_tap`, `coreaudio_device_tap`, `coreaudio_global_tap`, `coreaudio_input`), Linux native (`pipewire_tap`, `pulseaudio_tap`, `alsa_capture`), Windows native (`wasapi_loopback`, `wasapi_process_tap`), hardware (`e1da_adc`), real-time DSP (`dsp_tap_shm`, `dsp_tap_pipe`, `dsp_tap_file`), and networked (`http_stream`, `sdm_ctl_remote`) — can be attached in signal-chain order (`order`) and captured simultaneously.
5. **High-Sample-Rate & Native DSD / DoP Support:**
   Full precision up to `768 kHz` PCM (`384 kHz` Nyquist) plus automatic `DoP` (`0x05 / 0xFA`) unpacking (`sr_dsd = sr_pcm * 16`), Sony `.dsf`, Philips `.dff` (DSDIFF), raw `dsd_u32_be`/`dsd_u32_le`, 1-bit ΣΔ stability metrics, DoP word-level container auditing, and `35 kHz` (`> 140 dB @ > 70 kHz`) multi-stage linear-phase FIR demodulation.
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
│   ├── macos_coreaudio_tap.swift         # Universal2 (arm64 + Intel x86_64) macOS 13.0+/14.2+ CoreAudio HAL/Tap CLI
│   └── windows_wasapi_tap.cpp            # Native Windows 10 (2004+)/11 C++17 WASAPI Device & Process Loopback CLI
├── examples/
│   ├── README.md
│   ├── generate_examples.py              # Reproducible visual gallery generator
│   ├── 01_multi_probe_chain_workflow.py
│   ├── 02_shm_dsp_producer_demo.py
│   ├── 03_dsp_verification_suite.py
│   ├── 04_roadmap_v2_showcase.py
│   └── output/                           # Committed example PNG plots & sample_metrics.json
├── src/sdm_lab_audio_mcp/
│   ├── __init__.py
│   ├── server.py                         # MCP stdio entrypoint (37 tools; mcp 2.x MCPServer & 1.x FastMCP compatible)
│   ├── models.py                         # Pydantic schemas & anti-raw-array validators
│   ├── audio/
│   │   ├── devices.py                    # Cross-OS PortAudio enumeration & Host API priority (ASIO>WASAPI, JACK>PipeWire>ALSA)
│   │   ├── macos_tap.py                  # Python bridge for Universal2 native/macos_coreaudio_tap.swift
│   │   ├── linux_tap.py                  # PipeWire (pw-dump/pw-record), PulseAudio (pactl/parec), local /proc/asound + arecord
│   │   ├── windows_tap.py                # Python bridge for native/windows_wasapi_tap.cpp (auto-build or prebuilt .exe)
│   │   ├── dsd.py                        # DoP 0x05/0xFA unpack & audit, .dsf, .dff, DSD_U32, FIR demodulator, 1-bit stability
│   │   ├── probes.py                     # 19-source probe engine, 64-byte SDMP v1 POSIX+Win32 SHM ring, TCP/UDP/FIFO/Unix, HTTP/sdm-ctl
│   │   ├── capture.py                    # Loopback/E1DA backends, artifact persistence, LabState
│   │   ├── generator.py                  # Double-precision sine, 997Hz, CCIF, SMPTE, log-sweep, multitone
│   │   └── coreaudio_watch.py            # Non-blocking media & SR watcher (macOS Music.app, Linux MPRIS2, Windows WinRT SMTC)
│   ├── dsp/
│   │   ├── windowing.py                  # BH7, Kaiser, Hann, Parseval rFFT, sub-bin peak interpolation
│   │   ├── metrics.py                    # THD, THD+N, SNR, SINAD, ENOB, SDM OOB shaping, DSD stability, CCIF/SMPTE IMD
│   │   ├── freq_response.py              # Same-rate & cross-rate Farina deconvolution, group delay, analytical RBJ biquads
│   │   ├── spurs.py                      # >=16-segment Welch PSD + log2(f) NTF-slope detrending & Q >= 200 spur finder
│   │   ├── glitches.py                   # |d1|/|d2| clicks, AR(4) phase breaks, 4 Hz LPF DC plateau, mute, clip, DoP/DSD audit
│   │   ├── grid_check.py                 # 44.1/48 kHz grid ratio & aliasing/imaging verification
│   │   ├── track_monitor.py              # Live track segmentation, 4x True Peak (dBTP), crest, silence, tilt
│   │   ├── probe_compare.py              # Sub-sample auto-alignment, 20Hz-20kHz Null-Test, Welch FR, full OOB
│   │   ├── spectrogram.py                # NFFT/SR-invariant STFT, 2D Time x Band matrix + burst detector + ridge tracker, PNGs
│   │   ├── transitions.py                # Live toggle diagnostics (gain step, slew, phase/delay jump, dropouts, per-interval SINAD)
│   │   ├── stimulus.py                   # Reference WAV synthesizer (ISP, clipped master, DRC step, bandlimited noise, Dirac, 32-tone)
│   │   ├── bit_audit.py                  # 32-bit PCM bit-toggle histogram, R2R LSB mask, stuck bits, Bit-Exact ULP comparator
│   │   ├── dynamics.py                   # ITU-R BS.1770-4 LUFS/LRA, 16x True Peak, clipped plateaus, TT-DR, DRC/De-Esser trace
│   │   ├── filter_char.py                # Linear vs Minimum-Phase FIR passport (pre-ringing, group delay, ripple, stopband)
│   │   └── plots.py                      # THD plot, 3D waterfall, 1D Welch overlay, Bode FR (+ target curve), glitch cards, dashboards
│   └── tools/
│       ├── device_tools.py               # list_audio_devices, set_profile, get_adc_status, calibrate_gain
│       ├── capture_tools.py              # capture_buffer, detect_glitches, start_session, stop_session
│       ├── analysis_tools.py             # measure_sine, measure_modulator, measure_frequency_response, verify_grid, run_imd, analyze_track_session, analyze_live_transitions, audit_pcm_bit_activity, measure_dynamics_lufs_isp, measure_oversampler_filter
│       ├── probe_tools.py                # discover_probe_targets, attach_probe, configure_probe_chain, detach_probe, list_probes, capture_probes, start_probe_session, stop_probe_session, compare_probes, export_sdmp_header_template
│       ├── spectrogram_tools.py          # capture_spectrogram, query_time_frequency_matrix, render_chain_spectrograms, render_spectrum_overlay, render_thd_plot, render_3d_spectrogram, render_analysis_dashboard
│       ├── stimulus_tools.py             # generate_reference_stimulus
│       └── batch_tools.py                # run_batch_dsp_suite
└── tests/
    ├── test_dsp_synthetic.py
    ├── test_track_monitor_synthetic.py
    ├── test_models_contract.py
    ├── test_probes_and_spectrograms.py
    ├── test_roadmap_v2.py
    └── test_cross_platform.py
```

---

## 3. Native OS Audio Tap Helpers (macOS Universal2, Linux, Windows)

### A. macOS Apple Silicon (`arm64`) & Intel (`x86_64`) (`native/macos_coreaudio_tap.swift`)
- Compiled as a **Universal2** (`lipo`) binary targeting `macosx13.0+` with custom lock-free `AtomicInt64Box` (`OSMemoryBarrier` / `OSAtomic*64Barrier`) — zero dependency on macOS 15 `Synchronization`.
- **`list` (macOS 13.0+):** Queries CoreAudio HAL devices (`object_id`, `uid`, `name`, `nominal_sample_rate`, `input_channels`, `output_channels`, `output_streams`, `transport_type`, `hog_pid`, `is_alive`, `is_running`, `is_non_mixable`, `stream_format_summary`, `tap_capable`) and active CoreAudio client processes (macOS 14.2+).
- **`capture` (macOS 14.2+):** Pre-flight rejects `Exclusive Hog` / `Non-Mixable Integer` targets; supports stream-scoped process taps with `kAudioAggregateDeviceClockDeviceKey`; lock-free SPSC disk writer; live SR-change segmentation into `segments[]`.
- **`capture-multi` (macOS 14.2+):** Launches `≥ 2` taps in a single process, anchors `inInputTime->mHostTime` on first callback, and trims leading frames to `max(first_host_time_ns)` for `< 1` sample cross-probe hardware alignment.

### B. Linux PipeWire, PulseAudio & Headless ALSA (`src/sdm_lab_audio_mcp/audio/linux_tap.py`)
- Auto-discovers PipeWire (`pw-dump` -> `pw-record`), PulseAudio (`pactl -f json` -> `parec`), and local ALSA (`/proc/asound/card*/pcm*/sub*/hw_params` + `status` -> `arecord`) with zero extra Python packages.

### C. Windows 10 (2004+) & Windows 11 WASAPI (`native/windows_wasapi_tap.cpp`)
- Self-contained C++17 CLI helper (`ole32.lib mmdevapi.lib uuid.lib`) supporting `list` (render/capture endpoints + active `IAudioSessionManager2` session PIDs) and `capture` (shared `AUDCLNT_STREAMFLAGS_LOOPBACK` for global/device + `VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK` for per-process tree loopback, plus `--stdin-stop` graceful WAV flush).

---

## 4. DSP Measurement & Detection Contracts

- **1-Bit SDM Stability (`measure_modulator`):** Disables false PCM `|x| >= 0.999969` clipping on bipolar `{-1, +1}` DSD/DoP streams and evaluates `max_identical_bit_run` (`warn >= 20`, `critical modulator_rail_latch >= 32`), `max_modulation_index_64`, `transition_density_min/mean/max`, and `30 kHz` LPF `demodulated_true_peak_dbtp`.
- **NTF-Detrended Welch Spur Finder (`spurs.py`):** Uses `≥ 16`-segment Welch PSD (`BH7`), local robust OLS detrending in `log2(f)` excluding `±(hw+2)` bins, and `Q = f0 / BW_3dB >= 200` (resolution-capped for short windows) to eliminate false `hf_needle` triggers on steep 7th-order NTF slopes (`42+ dB/oct`).
- **DoP & DSD Glitch Audit (`detect_glitches`):** Audits `PCM_24`/`PCM_32` DoP words for `0x05 ↔ 0xFA` alternation breaks (`dop_marker_discontinuity`), mid-stream `0x00000000` (`dop_zero_word_corruption`), and DSD silence runs (`0x6969`/`0x9696`/`0xAAAA`/`0x5555`), then demodulates 1-bit streams via multi-stage Kaiser `beta=14` linear-phase FIR (`fc = 35 kHz`, `> 140 dB @ > 70 kHz`) to `176.4`/`192 kHz` FP64 for analog click/phase/DC/mute checks.
- **Cross-Rate Sweep FR & RBJ EQ (`measure_frequency_response`):** Exact rational common-`df` FFT deconvolution (`n_fft_dut = P*K`, `n_fft_ref = Q*K`, amplitude scale `sr_ref / sr_dut`) handles `48 kHz Ref → 768 kHz` (and demodulated DSD) DUTs, computes passband group delay, and evaluates analytical RBJ biquad cascades (`peaking`, `low_shelf`, `high_shelf`, `low_pass`, `high_pass`, `notch`, `band_pass`, `all_pass`, `preamp`) for sub-0.01 dB target verification.
- **DC Plateau Jump (`detect_glitches`):** Decimates to `~2.4 kHz`, pads edges with `50 ms` local means before zero-phase 4th-order Butterworth `4 Hz` LPF (eliminating edge phase ringing on short signals), and flags verified plateaus.
- **LLM 2D Time-Frequency Matrix (`query_time_frequency_matrix`):** Scans full fine-hop STFT frames (`~2–6 ms`) to catch transient bursts hidden by global averaging (`temporal_anomalies`), aggregates into a `≤ 60 × 16` JSON grid (`time_band_grid_dbfs`), and tracks per-step `local_sinad_db` / `local_thd_db` (`ridge_tracker`).
- **Digital Filter Passport (`measure_oversampler_filter`):** Excludes the monotonic main-lobe core between zero-crossings before measuring sidelobe `pre_ringing_energy_ratio_db` & `pre_ringing_duration_ms`, cleanly separating `Linear-Phase` (`≈ 0.0 dB`, flat GD) from `Minimum-Phase` (`< -180 dB`, `0.0 ms` pre-ringing).

---

## 5. Lock-Free POSIX Shared Memory Ring Contract (`dsp_tap_shm`)

Segment name: `shm:///sdm_probe_<name>`. Little-endian 64-byte header followed by interleaved frame ring (export ready-to-compile C/Swift/Rust templates with `export_sdmp_header_template()`):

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
