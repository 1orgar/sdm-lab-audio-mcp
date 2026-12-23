# Examples

All examples run completely offline using synthetic signals (zero external hardware required) and demonstrate the full multi-probe, DSP verification, and visualization workflow.

## Running the Examples

```bash
# Regenerate all 7 showcase PNG plots and sample_metrics.json in examples/output/
uv run python examples/generate_examples.py

# Example 1: Multi-probe chain configuration, concurrent capture & 20 Hz-20 kHz Null-Test
uv run python examples/01_multi_probe_chain_workflow.py

# Example 2: Lock-free POSIX Shared Memory (dsp_tap_shm) real-time streaming probe
uv run python examples/02_shm_dsp_producer_demo.py

# Example 3: Full 6-pillar DSP verification suite (glitches, log-sweep FR, IMD, SDM, grid, DoP)
uv run python examples/03_dsp_verification_suite.py

# Example 4: v0.4.0 showcase (2D TF matrix, live transitions, cross-rate RBJ FR, 20-bit R2R, LUFS/16x TP, FIR passport, batch suite)
uv run python examples/04_roadmap_v2_showcase.py
```

## Generated Visual Gallery (`examples/output/`)

| Plot | Tool Signature | Description |
| :--- | :--- | :--- |
| [01_multi_probe_chain_spectrograms.png](./output/01_multi_probe_chain_spectrograms.png) | `render_chain_spectrograms` | Stacked 3-stage spectrogram (`48 kHz source -> 8 kHz LPF -> 192 kHz SDM + 37.5 kHz idle tone`) |
| [02_thd_harmonics_analysis.png](./output/02_thd_harmonics_analysis.png) | `render_thd_plot` | 3-panel THD analysis: BH7 spectrum with `H1..H10` markers, harmonic bar chart + scorecard, cumulative integrated noise RMS |
| [03_3d_waterfall_spectrogram.png](./output/03_3d_waterfall_spectrogram.png) | `render_3d_spectrogram` | 3D surface/waterfall spectrogram (`Time × Freq × dBFS`) |
| [04_frequency_response_bode.png](./output/04_frequency_response_bode.png) | `measure_frequency_response` | Farina log-sweep Bode magnitude plot with `20/40/80 kHz` checkpoints, `0–20 kHz` passband zoom inset, and deconvolved linear impulse response |
| [05_spectrum_overlay_welch.png](./output/05_spectrum_overlay_welch.png) | `render_spectrum_overlay` | Multi-stage 1D Welch PSD overlay (`dBFS/√Hz`) with `±0.6 dB` passband flatness inset |
| [06_glitch_zoom_cards.png](./output/06_glitch_zoom_cards.png) | `detect_glitches` | `±5 ms` zoom oscillograms (`L/R` waveform + `|d2|`) for click, phase discontinuity, and hard clipping |
| [07_modulator_sdm_dashboard.png](./output/07_modulator_sdm_dashboard.png) | `render_analysis_dashboard:modulator_dashboard` | Wideband SDM spectrum, in-band zoom, and multi-band ultrasonic OOB noise density |
