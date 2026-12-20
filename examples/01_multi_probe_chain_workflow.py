"""Example 1: Multi-probe chain configuration, concurrent capture, Null-Test, and spectrograms.

Demonstrates attaching probes to multiple DSP stages, running synchronized capture,
comparing two stages (latency, Welch FR, audible 20 Hz-20 kHz Null-Test), and rendering
aligned stacked chain spectrograms.

Run with:
    uv run python examples/01_multi_probe_chain_workflow.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import firwin, resample_poly

from sdm_lab_audio_mcp.audio.generator import generate_multitone
from sdm_lab_audio_mcp.models import ProbeConfig
from sdm_lab_audio_mcp.server import create_server


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="sdm_lab_ex1_") as tmp:
        work = Path(tmp)
        mcp, _ = create_server(artifact_dir=work / "artifacts")
        tools = {name: tool.fn for name, tool in mcp._tool_manager._tools.items()}

        # Build two synthetic stage dumps: 48 kHz input -> 192 kHz upsampled with 25 ms latency
        sr_in, sr_out = 48000, 192000
        sig_in = generate_multitone(
            [40.0, 100.0, 440.0, 997.0, 3500.0, 10000.0, 18000.0],
            duration_s=1.5,
            sample_rate=sr_in,
            amplitude_dbfs=-6.0,
            channels=2,
        )
        taps = firwin(2 * 24 * 4 + 1, cutoff=0.25, window=("kaiser", 14.0))
        up = resample_poly(sig_in, 4, 1, axis=0, window=taps)
        delay_n = int(round(0.025 * sr_out))
        sig_out = np.zeros_like(up)
        sig_out[delay_n:] = up[:-delay_n]

        wav_in = work / "stage1_48k.wav"
        wav_out = work / "stage2_192k.wav"
        sf.write(str(wav_in), sig_in.astype(np.float32), sr_in, subtype="FLOAT")
        sf.write(str(wav_out), sig_out.astype(np.float32), sr_out, subtype="FLOAT")

        # 1. Atomically configure the probe chain in one call
        r_cfg = tools["configure_probe_chain"](
            probes=[
                ProbeConfig(
                    probe_id="stage1_input",
                    source_type="dsp_tap_file",
                    stage="source_output",
                    order=10,
                    endpoint=str(wav_in),
                ),
                ProbeConfig(
                    probe_id="stage2_upsampled",
                    source_type="dsp_tap_file",
                    stage="dsp_stage",
                    order=20,
                    endpoint=str(wav_out),
                ),
            ],
            replace_all=True,
        )
        print("Configured chain:", r_cfg.metrics["chain_order"])

        # 2. Capture all probes concurrently and render stacked spectrograms
        r_cap = tools["capture_probes"](duration_s=1.5, render_spectrograms=True, db_range_min="auto")
        print("Capture status:", r_cap.status, "Chain PNG:", r_cap.metrics["chain_spectrogram_png"])

        # 3. Compare Stage 1 -> Stage 2 with sub-sample alignment & audible Null-Test
        r_cmp = tools["compare_probes"](
            probe_a="stage1_input",
            probe_b="stage2_upsampled",
            auto_align=True,
            render_diff_spectrogram=True,
        )
        print("Comparison metrics:")
        print(
            json.dumps(
                {
                    "latency_ms": r_cmp.metrics["latency_ms"],
                    "audible_null_depth_db": r_cmp.metrics["audible_null_depth_db"],
                    "gain_delta_db": r_cmp.metrics["gain_delta_db"],
                    "fr_max_deviation_db": r_cmp.metrics["fr_max_deviation_db"],
                    "band_deltas_db": r_cmp.metrics["band_deltas_db"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
