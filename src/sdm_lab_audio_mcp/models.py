"""Pydantic schemas for unified MCP responses, probes, events, spectrograms, and errors."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BackendType = Literal[
    "loopback",
    "e1da",
    "coreaudio_tap",
    "linux_tap",
    "windows_tap",
    "dsp_tap",
    "multi_probe",
    "network_probe",
]
SourceMode = Literal["synthetic", "music_app_live"]
StatusType = Literal["ok", "warn", "fail", "error"]
SeverityType = Literal["info", "warn", "critical"]

ProbeSourceType = Literal[
    # Platform-neutral aliases (auto-dispatched to macOS CoreAudio / Linux PipeWire-Pulse-ALSA / Windows WASAPI)
    "audio_input",
    "process_tap",
    "device_tap",
    "global_tap",
    # macOS (Apple Silicon arm64 & Intel x86_64)
    "coreaudio_input",
    "coreaudio_process_tap",
    "coreaudio_device_tap",
    "coreaudio_global_tap",
    # Linux native
    "pipewire_tap",
    "pulseaudio_tap",
    "alsa_capture",
    # Windows 10/11 native
    "wasapi_loopback",
    "wasapi_process_tap",
    # Hardware ADC, internal DSP taps, & networked probes (all OSes)
    "e1da_adc",
    "dsp_tap_pipe",
    "dsp_tap_shm",
    "dsp_tap_file",
    "http_stream",
    "sdm_ctl_remote",
]

ProbeStage = Literal[
    "source_output",
    "dsp_stage",
    "virtual_interface",
    "render_device",
    "hardware_adc",
    "custom",
]

MAX_ANOMALIES_DEFAULT = 25
MAX_METRIC_SEQUENCE_LEN = 64


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_no_raw_arrays(obj: Any, path: str = "metrics") -> None:
    """Reject large numeric arrays/lists from leaking into LLM MCP responses."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _validate_no_raw_arrays(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_METRIC_SEQUENCE_LEN:
            raise ValueError(
                f"Raw array detected at '{path}' (length={len(obj)} > {MAX_METRIC_SEQUENCE_LEN}). "
                "Store large buffers in artifacts and return compact metrics only."
            )
        for idx, item in enumerate(obj):
            _validate_no_raw_arrays(item, f"{path}[{idx}]")
    elif type(obj).__module__ == "numpy" and hasattr(obj, "size") and getattr(obj, "ndim", 0) > 0:
        raise ValueError(
            f"Raw numpy ndarray detected at '{path}'. "
            "Store raw signals in artifacts and return compact scalar metrics only."
        )


class ErrorDetail(BaseModel):
    """Structured error payload for recoverable and fatal tool errors."""

    code: str
    message: str
    recoverable: bool = True
    hint: str | None = None


class Anomaly(BaseModel):
    """Compact anomaly entry returned in top-N anomaly lists."""

    kind: str = Field(
        description=(
            "Anomaly type: click, phase_discontinuity, dc_jump, mute_dropout, "
            "inter_track_click, clip, inter_sample_over, spur, idle_tone, hf_needle, "
            "grid_mismatch, aliasing_image, sr_switch, high_oob_noise, "
            "polarity_inverted, freq_response_deviation, probe_capture_failed."
        )
    )
    severity: SeverityType = "warn"
    timestamp_s: float | None = None
    frequency_hz: float | None = None
    level_db: float | None = None
    channel: int | None = None
    probe_id: str | None = None
    details: str


class ArtifactBundle(BaseModel):
    """Paths to persisted capture/analysis artifacts on disk."""

    wav_path: str | None = None
    npy_path: str | None = None
    npz_path: str | None = None
    json_path: str | None = None
    png_path: str | None = None


class AudioDeviceInfo(BaseModel):
    """CoreAudio / PortAudio device descriptor."""

    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_loopback_candidate: bool = False
    is_e1da_candidate: bool = False


class CoreAudioDeviceDetail(BaseModel):
    """Detailed native CoreAudio HAL device descriptor (includes output-only devices, Hog & Non-Mixable state)."""

    object_id: int
    uid: str
    name: str
    manufacturer: str = ""
    nominal_sample_rate: float = 0.0
    input_channels: int = 0
    output_channels: int = 0
    output_streams: int = 0
    transport_type: str = ""
    hog_pid: int = -1
    is_alive: bool = True
    is_running: bool = False
    is_non_mixable: bool = False
    stream_format_summary: str = ""
    tap_capable: bool = False


class CoreAudioProcessInfo(BaseModel):
    """Active CoreAudio client process descriptor tappable via macOS Process Tap."""

    object_id: int
    pid: int
    bundle_id: str = ""
    is_running_output: bool = False


class ProbeConfig(BaseModel):
    """Configuration for a single audio-chain measurement probe."""

    model_config = ConfigDict(extra="allow")

    probe_id: str = Field(description="Unique probe name, e.g. 'coreaudio_music', 'dsp_resampler', 'dac_render'.")
    source_type: ProbeSourceType = Field(
        description=(
            "Tap source kind: coreaudio_input, e1da_adc, coreaudio_process_tap, "
            "coreaudio_device_tap, coreaudio_global_tap, dsp_tap_pipe, dsp_tap_file."
        )
    )
    stage: ProbeStage = "custom"
    order: int = Field(default=100, description="Signal-chain order (smaller = earlier in chain).")
    device: str | int | None = Field(
        default=None,
        description="Device name/substring, CoreAudio UID, or PortAudio index.",
    )
    stream_index: int = Field(default=0, description="Output stream index for coreaudio_device_tap.")
    process_pid: int | None = Field(default=None, description="Target PID for coreaudio_process_tap.")
    bundle_id: str | None = Field(
        default=None,
        description="Target macOS bundle ID substring (e.g. 'com.apple.Music') for coreaudio_process_tap.",
    )
    endpoint: str | None = Field(
        default=None,
        description=(
            "Path or URI for dsp_tap_pipe (FIFO, unix://, udp://host:port), "
            "dsp_tap_shm (shm:///sdm_probe_<name>), or dsp_tap_file (.wav/.dsf/.dff/.f32/.npy)."
        ),
    )
    sample_rate: int | None = Field(
        default=None,
        description="Expected/requested sample rate in Hz (optional for self-describing taps/WAVs).",
    )
    channels: int = 2
    dtype: str = "float32"
    calibration_offset_db: float = 0.0
    input_range_vrms: float | None = None
    enabled: bool = True
    notes: str | None = None


class ProbeCaptureSummary(BaseModel):
    """Compact per-probe capture summary returned by multi-probe tools."""

    probe_id: str
    stage: ProbeStage
    order: int
    source_type: ProbeSourceType
    status: StatusType
    sample_rate: int
    channels: int
    duration_s: float
    detected_encoding: str = "pcm"
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    true_peak_dbtp: float | None = None
    clipped_samples: int = 0
    wav_path: str | None = None
    spectrogram_png_path: str | None = None
    error: str | None = None


class ProfileConfig(BaseModel):
    """Measurement profile configuration for single-backend or multi-probe setups."""

    model_config = ConfigDict(extra="allow")

    name: str
    backend: BackendType = "loopback"
    source_mode: SourceMode = "synthetic"
    input_device: str | int | None = "BlackHole 2ch"
    output_device: str | int | None = None
    sample_rate: int = 48000
    channels: int = 2
    dtype: str = "float32"
    audio_band_hz: tuple[float, float] = (20.0, 20000.0)
    oob_band_hz: tuple[float, float] | None = None
    calibration_offset_db: float = 0.0
    input_range_vrms: float | None = None
    notes: str | None = None


class CoreAudioEvent(BaseModel):
    """Event emitted by CoreAudio / Music.app watcher during a live session."""

    timestamp_s: float
    event_type: Literal[
        "sample_rate_changed",
        "track_changed",
        "player_state_changed",
        "position_jump",
        "device_changed",
        "watcher_note",
    ]
    old_value: str | float | None = None
    new_value: str | float | None = None
    details: str = ""


class MusicAppState(BaseModel):
    """Snapshot of macOS Music.app playback state."""

    available: bool = False
    running: bool = False
    player_state: str | None = None
    track_name: str | None = None
    artist: str | None = None
    album: str | None = None
    position_s: float | None = None
    duration_s: float | None = None
    error: str | None = None


class TrackSegment(BaseModel):
    """Energy- and boundary-segmented region of a live capture."""

    index: int
    start_s: float
    end_s: float
    duration_s: float
    is_silence: bool
    rms_dbfs: float
    peak_dbfs: float
    true_peak_dbtp: float
    crest_factor_db: float
    spectral_tilt_db_per_dec: float | None = None
    oob_energy_ratio_db: float | None = None
    boundary_click_detected: bool = False
    track_label: str | None = None


class SessionInfo(BaseModel):
    """Metadata describing an active or completed background capture session."""

    session_id: str
    active: bool
    profile: str
    backend: BackendType
    source_mode: SourceMode
    sample_rate: int
    channels: int
    started_at_utc: str
    stopped_at_utc: str | None = None
    elapsed_s: float = 0.0
    captured_frames: int = 0
    events_count: int = 0
    wav_path: str | None = None
    events_json_path: str | None = None
    probe_ids: list[str] = Field(default_factory=list)


class LabResponse(BaseModel):
    """Unified MCP response contract shared across all capture backends and probe topologies."""

    status: StatusType
    profile: str
    backend: BackendType
    sample_rate: int
    source_mode: SourceMode
    metrics: dict[str, Any] = Field(default_factory=dict)
    anomalies: list[Anomaly] = Field(default_factory=list)
    artifact_path: str | None = None
    artifacts: ArtifactBundle | None = None
    error: ErrorDetail | None = None
    timestamp_utc: str = Field(default_factory=utc_now_iso)

    @field_validator("metrics")
    @classmethod
    def check_compact_metrics(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_no_raw_arrays(value, "metrics")
        return value

    @field_validator("anomalies")
    @classmethod
    def cap_anomalies(cls, value: list[Anomaly]) -> list[Anomaly]:
        if len(value) <= MAX_ANOMALIES_DEFAULT:
            return value
        severity_rank = {"critical": 0, "warn": 1, "info": 2}
        ranked = sorted(
            value,
            key=lambda a: (
                severity_rank.get(a.severity, 3),
                -(a.level_db if a.level_db is not None else -999.0),
                a.timestamp_s if a.timestamp_s is not None else 0.0,
            ),
        )
        return ranked[:MAX_ANOMALIES_DEFAULT]
