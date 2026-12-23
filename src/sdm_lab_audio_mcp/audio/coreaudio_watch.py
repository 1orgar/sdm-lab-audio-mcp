"""Best-effort macOS CoreAudio & Music.app state watcher for live track sessions."""

from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time

from sdm_lab_audio_mcp.audio.devices import query_device_nominal_sr
from sdm_lab_audio_mcp.models import CoreAudioEvent, MusicAppState

_MUSIC_APPLESCRIPT = """
if application "Music" is running then
    tell application "Music"
        set pState to (player state as string)
        if pState is "playing" or pState is "paused" then
            set tName to name of current track
            set tArtist to artist of current track
            set tAlbum to album of current track
            set pPos to player position
            set tDur to duration of current track
            return "RUNNING|" & pState & "|" & tName & "|" & tArtist & "|" & tAlbum & "|" & pPos & "|" & tDur
        else
            return "RUNNING|" & pState & "|||||"
        end if
    end tell
else
    return "NOT_RUNNING"
end if
""".strip()


def _safe_float(val: str) -> float | None:
    try:
        return float(val.replace(",", "."))
    except Exception:
        return None


def _poll_linux_mpris_state(timeout_s: float = 1.0) -> MusicAppState:
    """Query active Linux MPRIS2 player via `playerctl` (MPD, Tidal, Spotify, Strawberry, etc.)."""
    if not shutil.which("playerctl"):
        return MusicAppState(available=False, running=False, error="playerctl (MPRIS2) not installed")
    try:
        proc = subprocess.run(
            [
                "playerctl",
                "metadata",
                "--format",
                "{{status}}|{{title}}|{{artist}}|{{album}}|{{position}}|{{mpris:length}}",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception as exc:
        return MusicAppState(available=False, running=False, error=str(exc))

    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return MusicAppState(available=True, running=False, player_state="stopped")

    parts = proc.stdout.strip().splitlines()[0].split("|")
    raw_st = (parts[0] if len(parts) > 0 else "stopped").strip().lower()
    pos_us = _safe_float(parts[4]) if len(parts) > 4 and parts[4] else None
    dur_us = _safe_float(parts[5]) if len(parts) > 5 and parts[5] else None
    return MusicAppState(
        available=True,
        running=True,
        player_state=raw_st or "stopped",
        track_name=parts[1] if len(parts) > 1 and parts[1] else None,
        artist=parts[2] if len(parts) > 2 and parts[2] else None,
        album=parts[3] if len(parts) > 3 and parts[3] else None,
        position_s=(pos_us / 1_000_000.0) if pos_us is not None else None,
        duration_s=(dur_us / 1_000_000.0) if dur_us is not None else None,
    )


def _poll_windows_smtc_state(timeout_s: float = 1.5) -> MusicAppState:
    """Best-effort Windows SMTC (GlobalSystemMediaTransportControls) media state poller."""
    ps_bin = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_bin:
        return MusicAppState(available=False, running=False, error="PowerShell not found for Windows SMTC")
    script = (
        "try { "
        "[Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime] | Out-Null; "
        "$mgr = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync().GetAwaiter().GetResult(); "
        "$s = $mgr.GetCurrentSession(); "
        "if (-not $s) { Write-Output 'NONE'; exit 0 }; "
        "$pb = $s.GetPlaybackInfo().PlaybackStatus.ToString(); "
        "$mp = $s.TryGetMediaPropertiesAsync().GetAwaiter().GetResult(); "
        "Write-Output (\"OK|$pb|$($mp.Title)|$($mp.Artist)|$($mp.AlbumTitle)\"); "
        "} catch { Write-Output 'UNAVAILABLE' }"
    )
    try:
        proc = subprocess.run(
            [ps_bin, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception as exc:
        return MusicAppState(available=False, running=False, error=str(exc))

    line = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else ""
    if not line or line == "UNAVAILABLE":
        return MusicAppState(available=False, running=False, error="Windows SMTC unavailable")
    if line == "NONE":
        return MusicAppState(available=True, running=False, player_state="stopped")
    parts = line.split("|")
    if len(parts) >= 2 and parts[0] == "OK":
        return MusicAppState(
            available=True,
            running=True,
            player_state=parts[1].strip().lower(),
            track_name=parts[2] if len(parts) > 2 and parts[2] else None,
            artist=parts[3] if len(parts) > 3 and parts[3] else None,
            album=parts[4] if len(parts) > 4 and parts[4] else None,
        )
    return MusicAppState(available=False, running=False, error=f"Unexpected SMTC output: {line}")


def poll_music_app_state(timeout_s: float = 1.0) -> MusicAppState:
    """Query active media player across macOS (Music.app), Linux (MPRIS2/playerctl), & Windows (SMTC)."""
    sys_name = platform.system()
    if sys_name == "Linux":
        return _poll_linux_mpris_state(timeout_s=timeout_s)
    if sys_name == "Windows":
        return _poll_windows_smtc_state(timeout_s=max(timeout_s, 1.5))
    if sys_name != "Darwin":
        return MusicAppState(available=False, running=False, error=f"Unsupported host OS: {sys_name}")

    try:
        proc = subprocess.run(
            ["osascript", "-e", _MUSIC_APPLESCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return MusicAppState(available=False, running=False, error="osascript not found")
    except subprocess.TimeoutExpired:
        return MusicAppState(available=True, running=False, error="osascript timed out")
    except Exception as exc:
        return MusicAppState(available=False, running=False, error=str(exc))

    if proc.returncode != 0:
        err = (proc.stderr or "").strip() or f"osascript exit {proc.returncode}"
        return MusicAppState(available=False, running=False, error=err)

    line = (proc.stdout or "").strip()
    if line == "NOT_RUNNING" or not line:
        return MusicAppState(available=True, running=False, player_state="stopped")

    parts = line.split("|")
    if len(parts) < 2 or parts[0] != "RUNNING":
        return MusicAppState(available=True, running=False, error=f"Unexpected output: {line}")

    return MusicAppState(
        available=True,
        running=True,
        player_state=parts[1] or None,
        track_name=parts[2] if len(parts) > 2 and parts[2] else None,
        artist=parts[3] if len(parts) > 3 and parts[3] else None,
        album=parts[4] if len(parts) > 4 and parts[4] else None,
        position_s=_safe_float(parts[5]) if len(parts) > 5 and parts[5] else None,
        duration_s=_safe_float(parts[6]) if len(parts) > 6 and parts[6] else None,
    )


class CoreAudioWatcher:
    """Background poller tracking CoreAudio sample-rate switches and Music.app track transitions."""

    def __init__(
        self,
        device_spec: str | int | None = None,
        poll_interval_s: float = 0.5,
        watch_music_app: bool = True,
    ) -> None:
        self.device_spec = device_spec
        self.poll_interval_s = max(0.15, float(poll_interval_s))
        self.watch_music_app = watch_music_app

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0: float = 0.0

        self._events: list[CoreAudioEvent] = []
        self._last_sr: float | None = None
        self._last_music: MusicAppState | None = None
        self._last_poll_t: float | None = None

    @property
    def events(self) -> list[CoreAudioEvent]:
        with self._lock:
            return list(self._events)

    @property
    def last_sample_rate(self) -> float | None:
        with self._lock:
            return self._last_sr

    @property
    def last_music_state(self) -> MusicAppState | None:
        with self._lock:
            return self._last_music

    def _emit(self, event: CoreAudioEvent) -> None:
        with self._lock:
            self._events.append(event)

    def poll_once(self, elapsed_s: float | None = None) -> tuple[float | None, MusicAppState | None]:
        """Execute a single poll tick and emit transition events if state changed."""
        now = time.monotonic()
        ts = elapsed_s if elapsed_s is not None else (now - self._t0 if self._t0 > 0 else 0.0)

        sr = query_device_nominal_sr(self.device_spec, direction="input")
        music = poll_music_app_state() if self.watch_music_app else None

        with self._lock:
            prev_sr = self._last_sr
            prev_music = self._last_music
            prev_t = self._last_poll_t
            self._last_sr = sr if sr is not None else prev_sr
            self._last_music = music
            self._last_poll_t = now

        if sr is not None and prev_sr is not None and abs(sr - prev_sr) > 1.0:
            self._emit(
                CoreAudioEvent(
                    timestamp_s=round(ts, 4),
                    event_type="sample_rate_changed",
                    old_value=prev_sr,
                    new_value=sr,
                    details=f"CoreAudio nominal sample rate switched {prev_sr:.0f} -> {sr:.0f} Hz",
                )
            )

        if music is not None and prev_music is not None and music.available:
            prev_track = f"{prev_music.artist or ''} - {prev_music.track_name or ''}".strip(" -")
            cur_track = f"{music.artist or ''} - {music.track_name or ''}".strip(" -")
            if cur_track and prev_track and cur_track != prev_track:
                self._emit(
                    CoreAudioEvent(
                        timestamp_s=round(ts, 4),
                        event_type="track_changed",
                        old_value=prev_track,
                        new_value=cur_track,
                        details=f"Music.app track changed: '{prev_track}' -> '{cur_track}'",
                    )
                )
            elif music.player_state != prev_music.player_state and music.player_state is not None:
                self._emit(
                    CoreAudioEvent(
                        timestamp_s=round(ts, 4),
                        event_type="player_state_changed",
                        old_value=prev_music.player_state,
                        new_value=music.player_state,
                        details=f"Music.app player state: {prev_music.player_state} -> {music.player_state}",
                    )
                )
            elif (
                music.player_state == "playing"
                and prev_music.player_state == "playing"
                and music.position_s is not None
                and prev_music.position_s is not None
                and prev_t is not None
                and cur_track == prev_track
            ):
                dt = now - prev_t
                expected_pos = prev_music.position_s + dt
                if abs(music.position_s - expected_pos) > max(2.0, dt * 2.0):
                    self._emit(
                        CoreAudioEvent(
                            timestamp_s=round(ts, 4),
                            event_type="position_jump",
                            old_value=round(prev_music.position_s, 2),
                            new_value=round(music.position_s, 2),
                            details=(
                                f"Music.app position discontinuity: expected ~{expected_pos:.1f}s, "
                                f"observed {music.position_s:.1f}s"
                            ),
                        )
                    )

        return sr, music

    def start(self, t0_monotonic: float | None = None) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._t0 = t0_monotonic if t0_monotonic is not None else time.monotonic()
        # Take initial baseline snapshot synchronously
        self.poll_once(elapsed_s=0.0)
        self._thread = threading.Thread(
            target=self._run_loop,
            name="sdm-coreaudio-watcher",
            daemon=True,
        )
        self._thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                self.poll_once()
            except Exception:
                continue

    def stop(self) -> list[CoreAudioEvent]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.events
