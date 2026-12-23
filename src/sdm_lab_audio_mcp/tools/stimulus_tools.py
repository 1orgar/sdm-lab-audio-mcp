"""Reference stimulus synthesizer MCP tool (`generate_reference_stimulus`)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sdm_lab_audio_mcp.audio.capture import LabState
from sdm_lab_audio_mcp.dsp.stimulus import synthesize_and_write_stimulus
from sdm_lab_audio_mcp.models import ArtifactBundle, ErrorDetail, LabResponse


def register_stimulus_tools(mcp: Any, state: LabState) -> None:
    """Register `generate_reference_stimulus` MCP tool."""

    @mcp.tool()
    def generate_reference_stimulus(
        preset: str = "inter_sample_peak",
        sample_rate: int = 48000,
        duration_s: float = 2.0,
        channels: int = 2,
        bit_format: str = "float64",
        amplitude_dbfs: float = -1.0,
        freq_hz: float = 997.0,
        f_start_hz: float = 20.0,
        f_end_hz: float | None = None,
        target_dbtp: float = 3.5,
        drive_db: float = 12.0,
        output_wav_path: str | None = None,
        seed: int = 42,
    ) -> LabResponse:
        """Synthesize a calibrated reference WAV file (Float64/Float32/PCM24/PCM32, 44.1-768 kHz) for DSP & mastering tests.

        Presets: 'inter_sample_peak', 'clipped_master', 'dynamic_program_step', 'bandlimited_white_noise',
        'dirac_impulse', 'multitone_32', 'sine', '997hz', 'ccif', 'smpte', 'log_sweep'.
        """
        p = state.active_profile
        if sample_rate < 8000 or sample_rate > 768000:
            return LabResponse(
                status="error",
                profile=p.name,
                backend=p.backend,
                sample_rate=p.sample_rate,
                source_mode="synthetic",
                metrics={},
                anomalies=[],
                error=ErrorDetail(
                    code="INVALID_SAMPLE_RATE",
                    message=f"sample_rate must be within [8000, 768000], got {sample_rate}",
                ),
            )
        if duration_s <= 0.0 or duration_s > 120.0:
            return LabResponse(
                status="error",
                profile=p.name,
                backend=p.backend,
                sample_rate=sample_rate,
                source_mode="synthetic",
                metrics={},
                anomalies=[],
                error=ErrorDetail(
                    code="INVALID_DURATION",
                    message=f"duration_s must be within (0, 120], got {duration_s}",
                ),
            )

        if output_wav_path is not None:
            target_path = Path(output_wav_path).expanduser().resolve()
        else:
            stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")[:21]
            safe_preset = preset.lower().strip().replace(" ", "_")
            target_path = state.artifact_dir / f"stimulus_{safe_preset}_{sample_rate}Hz_{bit_format}_{stamp}.wav"

        try:
            meta = synthesize_and_write_stimulus(
                preset=preset,
                output_wav_path=target_path,
                sample_rate=sample_rate,
                duration_s=duration_s,
                channels=channels,
                bit_format=bit_format,
                amplitude_dbfs=amplitude_dbfs,
                freq_hz=freq_hz,
                f_start_hz=f_start_hz,
                f_end_hz=f_end_hz,
                target_dbtp=target_dbtp,
                drive_db=drive_db,
                seed=seed,
            )
        except Exception as exc:
            return LabResponse(
                status="error",
                profile=p.name,
                backend=p.backend,
                sample_rate=sample_rate,
                source_mode="synthetic",
                metrics={},
                anomalies=[],
                error=ErrorDetail(code="STIMULUS_GEN_FAILED", message=str(exc)),
            )

        state.last_artifact_wav = meta["wav_path"]
        return LabResponse(
            status="ok",
            profile=p.name,
            backend=p.backend,
            sample_rate=sample_rate,
            source_mode="synthetic",
            metrics=meta,
            anomalies=[],
            artifact_path=meta["wav_path"],
            artifacts=ArtifactBundle(wav_path=meta["wav_path"]),
        )
