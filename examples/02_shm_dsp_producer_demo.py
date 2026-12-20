"""Example 2: Real-time lock-free POSIX Shared Memory (dsp_tap_shm) probe streaming.

Shows how an external DSP process (C/C++/Swift/Rust/Python) can push raw PCM frames into
a 64-byte SDMP v1 shared-memory ring (`shm:///sdm_probe_demo`) while sdm-lab-audio-mcp
reads and visualizes it without disk I/O or UDP packet loss.

Run with:
    uv run python examples/02_shm_dsp_producer_demo.py
"""

from __future__ import annotations

import tempfile
import threading
import time
import uuid
from pathlib import Path

from sdm_lab_audio_mcp.audio.generator import generate_997hz
from sdm_lab_audio_mcp.audio.probes import ShmRingWriter
from sdm_lab_audio_mcp.server import create_server


def main() -> None:
    sr = 96000
    dur = 0.5
    shm_name = f"sdm_probe_demo_{uuid.uuid4().hex[:6]}"
    pcm = generate_997hz(dur, sr, amplitude_dbfs=-3.0, channels=2).astype("<f4").tobytes()

    writer = ShmRingWriter(shm_name, sample_rate=sr, channels=2, dtype="float32", capacity_frames=65536)
    try:
        def _stream_frames() -> None:
            time.sleep(0.05)
            chunk = 8192
            for off in range(0, len(pcm), chunk):
                writer.write_bytes(pcm[off : off + chunk])
                time.sleep(0.005)

        prod = threading.Thread(target=_stream_frames, daemon=True)
        prod.start()

        with tempfile.TemporaryDirectory(prefix="sdm_lab_ex2_") as tmp:
            mcp, _ = create_server(artifact_dir=Path(tmp))
            tools = {name: tool.fn for name, tool in mcp._tool_manager._tools.items()}

            tools["attach_probe"](
                probe_id="dsp_shm_stage",
                source_type="dsp_tap_shm",
                stage="dsp_stage",
                order=10,
                endpoint=f"shm:///{shm_name}",
                channels=2,
            )
            r_cap = tools["capture_probes"](
                probe_ids=["dsp_shm_stage"],
                duration_s=dur,
                render_spectrograms=True,
                n_fft=2048,
            )
            prod.join(timeout=3.0)
            p0 = r_cap.metrics["probes"][0]
            print(f"Captured SHM probe '{p0['probe_id']}': fs={p0['sample_rate']} Hz, peak={p0['peak_dbfs']} dBFS")

            r_sine = tools["measure_sine"](probe_id="dsp_shm_stage", expected_freq_hz=997.0)
            print(
                f"SHM Sine Quality: f0={r_sine.metrics['fundamental_hz']} Hz, "
                f"SINAD={r_sine.metrics['sinad_db']} dB, ENOB={r_sine.metrics['enob']} bits"
            )
    finally:
        writer.close(unlink=True)


if __name__ == "__main__":
    main()
