"""MCP server entrypoint (stdio) for sdm-lab-audio-mcp."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from mcp.server import MCPServer as FastMCP
except ImportError:  # mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP

from sdm_lab_audio_mcp.audio.capture import LabState
from sdm_lab_audio_mcp.tools.analysis_tools import register_analysis_tools
from sdm_lab_audio_mcp.tools.batch_tools import register_batch_tools
from sdm_lab_audio_mcp.tools.capture_tools import register_capture_tools
from sdm_lab_audio_mcp.tools.device_tools import register_device_tools
from sdm_lab_audio_mcp.tools.probe_tools import register_probe_tools
from sdm_lab_audio_mcp.tools.spectrogram_tools import register_spectrogram_tools
from sdm_lab_audio_mcp.tools.stimulus_tools import register_stimulus_tools


def create_server(
    profiles_path: Path | None = None,
    artifact_dir: Path | None = None,
) -> tuple[FastMCP, LabState]:
    """Instantiate MCP server and register device, capture, probe, spectrogram, and DSP analysis tools."""
    env_profiles = os.environ.get("SDM_LAB_PROFILES_PATH")
    env_artifacts = os.environ.get("SDM_LAB_ARTIFACT_DIR")

    resolved_profiles = profiles_path or (Path(env_profiles) if env_profiles else None)
    resolved_artifacts = artifact_dir or (Path(env_artifacts) if env_artifacts else None)

    state = LabState(profiles_path=resolved_profiles, artifact_dir=resolved_artifacts)
    mcp = FastMCP(
        name="sdm-lab-audio-mcp",
        instructions=(
            "Universal macOS audio-chain & DSP probing MCP server. Attach named probes "
            "at arbitrary tap points (CoreAudio process/device/global taps, loopback/virtual "
            "interfaces, internal DSP pipes/files, E1DA Cosmos ADC), capture synchronized buffers "
            "and high-dynamic-range spectrograms, compare stages, and run audio/SDM DSP checks. "
            "Always returns compact metrics, top-N anomalies, and artifact paths without raw audio arrays."
        ),
    )

    register_device_tools(mcp, state)
    register_capture_tools(mcp, state)
    register_analysis_tools(mcp, state)
    register_probe_tools(mcp, state)
    register_spectrogram_tools(mcp, state)
    register_stimulus_tools(mcp, state)
    register_batch_tools(mcp, state)
    return mcp, state


def main() -> None:
    """Run the MCP server over stdio transport."""
    mcp, _ = create_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
