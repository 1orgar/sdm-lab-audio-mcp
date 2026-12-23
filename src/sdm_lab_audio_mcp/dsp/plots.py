"""Rich diagnostic audio & DSP visualizations: THD plots, 3D spectrograms, spectrum overlays, glitch cards, and dashboards.

Every generated plot is stamped with the tool-name watermark via `save_figure_with_signature`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3D projection
from scipy.signal import welch

from sdm_lab_audio_mcp.dsp.metrics import (
    measure_imd,
    measure_modulator_metrics,
    measure_sine_metrics,
)
from sdm_lab_audio_mcp.dsp.spectrogram import (
    SpectrogramData,
    compute_spectrogram_data,
    resolve_db_range,
    save_figure_with_signature,
)
from sdm_lab_audio_mcp.dsp.track_monitor import compute_true_peak_dbtp
from sdm_lab_audio_mcp.dsp.windowing import compute_rfft_spectrum, ensure_2d, linear_to_db
from sdm_lab_audio_mcp.models import Anomaly


def render_spectrum_overlay_png(
    probe_signals: list[tuple[str, np.ndarray, int]],
    output_png: Path,
    title: str = "Multi-Probe 1D Spectrum Overlay",
    unit: str = "dbfs_rt_hz",  # "dbfs_rt_hz" | "dbfs"
    freq_scale: str = "log",
    n_fft: int = 65536,
    freq_range_hz: tuple[float, float] | None = None,
    db_range: tuple[float, float] | None = None,
    passband_inset: bool = True,
    tool_name: str = "render_spectrum_overlay",
) -> tuple[Path, dict[str, Any]]:
    """Render overlaid calibrated 1D Welch PSD curves for multiple probes + optional 0-24 kHz ±0.5 dB inset."""
    if not probe_signals:
        raise ValueError("probe_signals must not be empty")

    fig, ax = plt.subplots(1, 1, figsize=(13, 6.2), constrained_layout=True)
    curves: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    max_nyq = 0.0
    per_probe_summary: list[dict[str, Any]] = []

    for label, sig, sr in probe_signals:
        arr = ensure_2d(sig)
        mono = np.mean(arr, axis=1)
        mono = mono - float(np.mean(mono))
        max_pow2 = 1 << int(np.floor(np.log2(max(mono.shape[0], 256))))
        nperseg = min(int(n_fft), 262144, max(256, max_pow2))
        scaling = "density" if unit == "dbfs_rt_hz" else "spectrum"
        freqs, psd = welch(mono, fs=float(sr), window="hann", nperseg=nperseg, scaling=scaling)
        # Convert one-sided power/density to dBFS (or dBFS/rtHz)
        vals_db = 10.0 * np.log10(np.maximum(psd, 1e-30))
        curves.append((label, freqs, vals_db, sr))
        max_nyq = max(max_nyq, sr * 0.5)

        inband = (freqs >= 20.0) & (freqs <= min(20000.0, sr * 0.48))
        oob = (freqs >= 24000.0) & (freqs <= sr * 0.49)
        per_probe_summary.append(
            {
                "label": label,
                "sample_rate": sr,
                "nperseg": nperseg,
                "inband_peak_db": round(float(np.max(vals_db[inband])), 2) if np.any(inband) else None,
                "inband_median_db": round(float(np.median(vals_db[inband])), 2) if np.any(inband) else None,
                "oob_median_db": round(float(np.median(vals_db[oob])), 2) if np.any(oob) else None,
            }
        )

    f_lo = freq_range_hz[0] if freq_range_hz else (20.0 if freq_scale == "log" else 0.0)
    f_hi = min(freq_range_hz[1], max_nyq) if freq_range_hz else max_nyq

    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(curves))))
    for idx, (label, freqs, vals_db, sr) in enumerate(curves):
        mask = (freqs >= max(f_lo, 1.0 if freq_scale == "log" else 0.0)) & (freqs <= min(f_hi, sr * 0.5))
        ax.plot(
            freqs[mask],
            vals_db[mask],
            linewidth=1.15,
            alpha=0.88,
            color=colors[idx % len(colors)],
            label=f"{label} ({sr // 1000 if sr % 1000 == 0 else sr / 1000:.1f} kHz)",
        )

    if freq_scale == "log":
        ax.set_xscale("log")
    ax.set_xlim(max(f_lo, 10.0) if freq_scale == "log" else f_lo, f_hi)
    if db_range is not None:
        ax.set_ylim(db_range[0], db_range[1])
    else:
        ax.set_ylim(-210.0, 5.0)
    if max_nyq > 24000.0 and f_lo < 20000.0 < f_hi:
        ax.axvline(20000.0, color="#0099cc", linestyle=":", linewidth=1.0, alpha=0.8, label="20 kHz")

    ylabel = "PSD (dBFS/√Hz)" if unit == "dbfs_rt_hz" else "Power Spectrum (dBFS)"
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.88)

    # Optional passband 0-24 kHz flatness inset (relative to first curve or passband median)
    if passband_inset and len(curves) >= 2 and max_nyq >= 24000.0:
        ax_in = ax.inset_axes([0.07, 0.08, 0.38, 0.34])
        ref_label, ref_f, ref_db, _ = curves[0]
        pb_mask = (ref_f >= 20.0) & (ref_f <= 22000.0)
        pb_grid = ref_f[pb_mask]
        if pb_grid.size >= 8:
            ref_vals = ref_db[pb_mask]
            ax_in.axhline(0.0, color="#444444", linewidth=0.8, linestyle="--")
            for idx, (label, freqs, vals_db, _) in enumerate(curves[1:], start=1):
                interp_db = np.interp(pb_grid, freqs, vals_db)
                delta = interp_db - ref_vals
                # Center around 1 kHz median so passband flatness / ZOH sinc^-1 tilt is crystal clear
                mid_m = (pb_grid >= 200.0) & (pb_grid <= 2000.0)
                offset = float(np.median(delta[mid_m])) if np.any(mid_m) else 0.0
                ax_in.plot(
                    pb_grid / 1000.0,
                    delta - offset,
                    linewidth=1.0,
                    color=colors[idx % len(colors)],
                    label=f"{label} − {ref_label}",
                )
            ax_in.set_xlim(0.0, 22.0)
            ax_in.set_ylim(-0.6, 0.6)
            ax_in.set_title("Passband Flatness vs Stage #1 (±0.6 dB)", fontsize=7.5, fontweight="bold")
            ax_in.set_xlabel("kHz", fontsize=7)
            ax_in.set_ylabel("Δ dB", fontsize=7)
            ax_in.tick_params(labelsize=6.5)
            ax_in.grid(True, alpha=0.3, linestyle=":")

    save_figure_with_signature(fig, output_png, tool_name=tool_name)
    return output_png, {
        "unit": unit,
        "freq_scale": freq_scale,
        "probe_count": len(curves),
        "probes": per_probe_summary,
    }


def render_glitch_cards_png(
    signal: np.ndarray,
    sample_rate: int,
    anomalies: list[Anomaly],
    output_png: Path,
    window_ms: float = 5.0,
    max_cards: int = 4,
    tool_name: str = "detect_glitches",
) -> Path | None:
    """Render zoom oscillogram cards (±5 ms L/R waveform + |d2| trace) for top-4 glitch events."""
    arr = ensure_2d(signal)
    n_samples, n_ch = arr.shape
    timed = [a for a in anomalies if a.timestamp_s is not None][:max_cards]
    if not timed or n_samples < 16:
        return None

    half_n = max(16, int(round(sample_rate * (window_ms / 1000.0))))
    n_cards = len(timed)
    fig, axes = plt.subplots(
        n_cards,
        2,
        figsize=(13, max(3.2, 2.7 * n_cards)),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(f"Glitch Zoom Oscillograms (Top {n_cards} Events, ±{window_ms:.1f} ms)", fontsize=12, fontweight="bold")

    for row, anom in enumerate(timed):
        center = int(round((anom.timestamp_s or 0.0) * sample_rate))
        i0 = max(0, center - half_n)
        i1 = min(n_samples, center + half_n)
        seg = arr[i0:i1]
        t_ms = (np.arange(i0, i1, dtype=np.float64) - center) * (1000.0 / float(sample_rate))

        ax_w = axes[row, 0]
        ax_d = axes[row, 1]

        for c in range(min(n_ch, 2)):
            ax_w.plot(t_ms, seg[:, c], linewidth=0.95, alpha=0.88, label=f"ch{c}")
        ax_w.axvline(0.0, color="#d62728", linestyle="--", linewidth=0.9, alpha=0.8)
        ax_w.set_title(
            f"#{row + 1} {anom.kind} [{anom.severity}] @ {anom.timestamp_s:.4f}s (ch{anom.channel})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_w.set_ylabel("Amplitude")
        ax_w.grid(True, alpha=0.25, linestyle="--")
        ax_w.legend(loc="upper right", fontsize=7.5)

        ch_idx = anom.channel if (anom.channel is not None and 0 <= anom.channel < n_ch) else 0
        if seg.shape[0] >= 4:
            d2 = np.abs(np.diff(seg[:, ch_idx], n=2))
            ax_d.plot(t_ms[1:-1], d2, color="#ff7f0e", linewidth=0.95)
        ax_d.axvline(0.0, color="#d62728", linestyle="--", linewidth=0.9, alpha=0.8)
        ax_d.set_title(f"|d²x/dt²| 2nd-Difference Trace (ch{ch_idx})", fontsize=9)
        ax_d.set_ylabel("|d2|")
        ax_d.grid(True, alpha=0.25, linestyle="--")

    axes[-1, 0].set_xlabel("Offset from event (ms)")
    axes[-1, 1].set_xlabel("Offset from event (ms)")
    return save_figure_with_signature(fig, output_png, tool_name=tool_name)


def render_thd_plot_png(
    signal: np.ndarray,
    sample_rate: int,
    output_png: Path,
    title: str = "THD / Harmonics & Noise Analysis",
    expected_freq_hz: float | None = None,
    audio_band_hz: tuple[float, float] = (20.0, 20000.0),
    max_harmonics: int = 10,
    window: str = "bh7",
    freq_scale: str = "log",
    calibration_offset_db: float = 0.0,
    tool_name: str = "render_thd_plot",
) -> tuple[Path, dict[str, Any]]:
    """Render a comprehensive 3-panel THD diagnostic plot: FFT with H1..H10 markers, harmonic bar chart, and cumulative noise RMS."""
    arr = ensure_2d(signal)
    sine_res = measure_sine_metrics(
        arr,
        sample_rate=sample_rate,
        expected_freq_hz=expected_freq_hz,
        audio_band_hz=audio_band_hz,
        max_harmonics=max_harmonics,
        window=window,
        calibration_offset_db=calibration_offset_db,
    )
    m = sine_res["metrics"]
    ch0 = m["per_channel"][0]
    f0 = float(ch0["fundamental_hz"])
    spec = compute_rfft_spectrum(arr[:, 0], sample_rate, window=window, remove_dc=True)
    nyquist = sample_rate * 0.5

    fig = plt.figure(figsize=(13.5, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0])
    ax_fft = fig.add_subplot(gs[0, :])
    ax_bar = fig.add_subplot(gs[1, 0])
    ax_cum = fig.add_subplot(gs[1, 1])

    # Top panel: Full calibrated BH7 spectrum with fundamental & harmonics annotated
    f_lo = 20.0 if freq_scale == "log" else 0.0
    f_hi = nyquist * 0.99
    mask = (spec.freqs >= max(f_lo, spec.df_hz)) & (spec.freqs <= f_hi)
    mag_db = spec.mag_db + calibration_offset_db
    ax_fft.plot(spec.freqs[mask], mag_db[mask], color="#1f77b4", linewidth=0.85, alpha=0.92, label="BH7 Spectrum (ch0)")

    # Mark fundamental
    ax_fft.scatter([f0], [ch0["fundamental_dbfs"]], color="#2ca02c", s=45, zorder=5, label=f"F0 = {f0:.2f} Hz ({ch0['fundamental_dbfs']:.2f} dBFS)")
    # Mark harmonics H2..H10
    h_freqs: list[float] = []
    h_levels: list[float] = []
    for h_label, h_dbc in ch0["harmonics_dbc"].items():
        h_num = int(h_label[1:])
        fh = f0 * h_num
        if fh < f_hi:
            lvl = ch0["fundamental_dbfs"] + h_dbc
            h_freqs.append(fh)
            h_levels.append(lvl)
            ax_fft.annotate(
                f"{h_label}\n{h_dbc:.1f}",
                xy=(fh, lvl),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.2,
                color="#d62728",
                fontweight="bold",
            )
    if h_freqs:
        ax_fft.scatter(h_freqs, h_levels, color="#d62728", marker="v", s=36, zorder=5, label="Harmonics H2..Hn")

    if nyquist > 24000.0:
        ax_fft.axvline(20000.0, color="#00aacc", linestyle=":", linewidth=1.1, label="20 kHz audio band")
    if freq_scale == "log":
        ax_fft.set_xscale("log")
    ax_fft.set_xlim(max(20.0, f_lo) if freq_scale == "log" else f_lo, f_hi)
    floor_low = float(np.percentile(mag_db[mask], 10.0)) if np.any(mask) else -140.0
    ax_fft.set_ylim(max(-210.0, min(-130.0, floor_low - 15.0)), 8.0)
    ax_fft.set_xlabel("Frequency (Hz)")
    ax_fft.set_ylabel("Magnitude (dBFS)")
    ax_fft.set_title(f"{title}  (fs={sample_rate} Hz | N={arr.shape[0]} | {window})", fontsize=11.5, fontweight="bold")
    ax_fft.grid(True, which="both", alpha=0.25, linestyle="--")
    ax_fft.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Bottom-left panel: Harmonics H2..H10 bar chart + scorecard
    h_keys = list(ch0["harmonics_dbc"].keys())
    h_vals = [ch0["harmonics_dbc"][k] for k in h_keys]
    if h_keys:
        base_floor = min(-150.0, min(h_vals) - 10.0)
        heights = [v - base_floor for v in h_vals]
        bars = ax_bar.bar(h_keys, heights, bottom=base_floor, color="#d62728", alpha=0.82, edgecolor="#7f1515")
        ax_bar.set_ylim(base_floor, 0.0)
        for bar, val in zip(bars, h_vals, strict=True):
            ax_bar.text(
                bar.get_x() + bar.get_width() * 0.5,
                val + 2.0,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax_bar.set_ylabel("Level (dBc)")
    ax_bar.set_title("Harmonic Distortion Spectrum (dBc)", fontsize=10, fontweight="bold")
    ax_bar.grid(True, axis="y", alpha=0.25, linestyle="--")

    scorecard = (
        f"THD:    {m['thd_db']:.2f} dB ({ch0['thd_percent']:.5f}%)\n"
        f"THD+N:  {m['thd_n_db']:.2f} dB ({ch0['thd_n_percent']:.5f}%)\n"
        f"SNR:    {m['snr_db']:.2f} dB\n"
        f"SINAD:  {m['sinad_db']:.2f} dB\n"
        f"ENOB:   {m['enob']:.2f} bits"
        + (f"\nOOB:    {m['oob_noise_dbfs']:.2f} dBFS" if m.get("oob_noise_dbfs") is not None else "")
    )
    ax_bar.text(
        0.97,
        0.96,
        scorecard,
        transform=ax_bar.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        fontfamily="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fc", "edgecolor": "#8899aa", "alpha": 0.92},
    )

    # Bottom-right panel: Cumulative Integrated Noise RMS vs Frequency (excludes fundamental & harmonics)
    hw = spec.window.main_lobe_half_width
    noise_pow = spec.power_rms.copy()
    noise_pow[: min(noise_pow.shape[0], hw + 2)] = 0.0
    for h_num in range(1, max_harmonics + 1):
        fh = f0 * h_num
        if fh >= nyquist:
            break
        c_bin = int(round(fh / spec.df_hz))
        noise_pow[max(0, c_bin - hw) : min(noise_pow.shape[0], c_bin + hw + 1)] = 0.0
    cum_pow = np.cumsum(noise_pow)
    cum_db = 10.0 * np.log10(np.maximum(cum_pow, 1e-30)) + calibration_offset_db
    ax_cum.plot(spec.freqs[mask], cum_db[mask], color="#9467bd", linewidth=1.35)
    if freq_scale == "log":
        ax_cum.set_xscale("log")
    ax_cum.set_xlim(max(20.0, f_lo) if freq_scale == "log" else f_lo, f_hi)
    if nyquist > 24000.0:
        ax_cum.axvline(20000.0, color="#00aacc", linestyle=":", linewidth=1.0)
    ax_cum.set_xlabel("Upper Integration Frequency (Hz)")
    ax_cum.set_ylabel("Cumulative Noise RMS (dBFS)")
    ax_cum.set_title("Cumulative Integrated Noise (Excl. F0 & Harmonics)", fontsize=10, fontweight="bold")
    ax_cum.grid(True, which="both", alpha=0.25, linestyle="--")

    save_figure_with_signature(fig, output_png, tool_name=tool_name)
    return output_png, sine_res


def render_3d_spectrogram_png(
    spec: SpectrogramData,
    output_png: Path,
    title: str = "3D Spectrogram Waterfall",
    freq_scale: str = "log",
    freq_range_hz: tuple[float, float] | None = None,
    db_range: tuple[float, float] = (-140.0, 0.0),
    elev: float = 32.0,
    azim: float = -55.0,
    cmap: str = "magma",
    tool_name: str = "render_3d_spectrogram",
) -> Path:
    """Render a publication-grade 3D surface/waterfall spectrogram (Time × Frequency × dBFS)."""
    nyquist = spec.sample_rate * 0.5
    f_lo = freq_range_hz[0] if freq_range_hz else (20.0 if freq_scale == "log" else 0.0)
    if freq_scale == "log":
        f_lo = max(f_lo, max(10.0, spec.freqs[1] if spec.freqs.size > 1 else 20.0))
    f_hi = min(freq_range_hz[1], nyquist) if freq_range_hz else nyquist

    mask = (spec.freqs >= f_lo) & (spec.freqs <= f_hi)
    if not np.any(mask):
        mask = np.ones_like(spec.freqs, dtype=bool)
    f_sub = spec.freqs[mask]
    z_sub = spec.mag_db[mask, :]

    # Downsample gracefully to ~140 × 120 mesh via max-pooling so sharp tones & idle needles stay crisp in 3D!
    max_t, max_f = 130, 120
    t_vals = spec.times
    if z_sub.shape[1] > max_t:
        st_t = int(np.ceil(z_sub.shape[1] / max_t))
        nt = (z_sub.shape[1] // st_t) * st_t
        z_sub = z_sub[:, :nt].reshape(z_sub.shape[0], -1, st_t).max(axis=2)
        t_vals = t_vals[:nt:st_t]
    if z_sub.shape[0] > max_f:
        if freq_scale == "log":
            # Log-spaced frequency bins preserve both bass and ultrasonic resolution cleanly in 3D!
            edges = np.geomspace(max(f_lo, 10.0), f_hi, max_f + 1)
            f_new = np.sqrt(edges[:-1] * edges[1:])
            z_new = np.full((max_f, z_sub.shape[1]), db_range[0], dtype=np.float64)
            for idx, (e0, e1) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
                bm = (f_sub >= e0) & (f_sub < e1)
                if np.any(bm):
                    z_new[idx, :] = np.max(z_sub[bm, :], axis=0)
            f_sub, z_sub = f_new, z_new
        else:
            st_f = int(np.ceil(z_sub.shape[0] / max_f))
            nf = (z_sub.shape[0] // st_f) * st_f
            z_sub = z_sub[:nf, :].reshape(-1, st_f, z_sub.shape[1]).max(axis=1)
            f_sub = f_sub[:nf:st_f]

    z_clipped = np.clip(z_sub, db_range[0], db_range[1])
    y_coord = np.log10(np.maximum(f_sub, 1.0)) if freq_scale == "log" else (f_sub / 1000.0)
    T_grid, Y_grid = np.meshgrid(t_vals, y_coord)

    fig = plt.figure(figsize=(13, 7.6), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(
        T_grid,
        Y_grid,
        z_clipped,
        cmap=cmap,
        vmin=db_range[0],
        vmax=db_range[1],
        linewidth=0.0,
        antialiased=True,
        rcount=min(120, z_clipped.shape[0]),
        ccount=min(130, z_clipped.shape[1]),
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("Time (s)", labelpad=8)
    if freq_scale == "log":
        ax.set_ylabel("Frequency (Hz, log)", labelpad=10)
        tick_hz = [f for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000) if f_lo <= f <= f_hi]
        if tick_hz:
            ax.set_yticks([np.log10(f) for f in tick_hz])
            ax.set_yticklabels([f"{f // 1000}k" if f >= 1000 else str(f) for f in tick_hz], fontsize=8)
    else:
        ax.set_ylabel("Frequency (kHz)", labelpad=10)
    ax.set_zlabel("Level (dBFS)", labelpad=8)
    ax.set_zlim(db_range[0], db_range[1])
    ax.set_title(
        f"{title}  (fs={int(round(spec.sample_rate))} Hz | NFFT={spec.n_fft} | {spec.window_name})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    cbar = fig.colorbar(surf, ax=ax, shrink=0.65, aspect=18, pad=0.08)
    cbar.set_label("Level (dBFS)")

    return save_figure_with_signature(fig, output_png, tool_name=tool_name)


def render_analysis_dashboard_png(
    signal: np.ndarray,
    sample_rate: int,
    output_png: Path,
    plot_type: str = "full_dashboard",
    title: str = "Audio Signal Diagnostic Dashboard",
    imd_mode: str = "ccif",
    expected_freq_hz: float | None = None,
    calibration_offset_db: float = 0.0,
    tool_name: str = "render_analysis_dashboard",
) -> tuple[Path, dict[str, Any]]:
    """Render specialized engineering diagnostic charts.

    Supported `plot_type`:
    - `waveform_dynamics`: Stereo waveform + sliding RMS/Peak/True-Peak envelope + Crest Factor + Sample Histogram
    - `phase_lissajous`: Stereo L-vs-R Lissajous scope + rolling L/R phase correlation + Mid/Side balance
    - `imd_plot`: CCIF (19+20 kHz) or SMPTE (60 Hz + 7 kHz) zoomed intermodulation spectrum
    - `modulator_dashboard`: Wideband SDM/DSD PSD + multi-band OOB noise density bars + passband zoom
    - `full_dashboard`: 2×2 overview (Waveform/RMS, BH7 Spectrum, Spectrogram, Phase Correlation & Distribution)
    """
    arr = ensure_2d(signal)
    n_samples, n_ch = arr.shape
    sr = float(sample_rate)
    ptype = plot_type.lower().strip()
    meta: dict[str, Any] = {"plot_type": ptype, "sample_rate": sample_rate, "channels": n_ch}

    if ptype == "waveform_dynamics":
        fig, axes = plt.subplots(3, 1, figsize=(13, 8.8), constrained_layout=True)
        # Downsample waveform envelope cleanly for plotting
        step = max(1, n_samples // 4000)
        t_ds = np.arange(0, n_samples, step) / sr
        for c in range(min(n_ch, 2)):
            axes[0].plot(t_ds, arr[::step, c], linewidth=0.7, alpha=0.82, label=f"ch{c}")
        axes[0].set_ylim(-1.08, 1.08)
        axes[0].axhline(1.0, color="#d62728", linestyle=":", linewidth=0.8)
        axes[0].axhline(-1.0, color="#d62728", linestyle=":", linewidth=0.8)
        axes[0].set_ylabel("Amplitude")
        axes[0].set_title(f"{title} — Waveform & Headroom", fontsize=11, fontweight="bold")
        axes[0].grid(True, alpha=0.25, linestyle="--")
        axes[0].legend(loc="upper right", fontsize=8)

        # Sliding 50 ms RMS, Peak, and Crest Factor
        win = max(32, int(round(sr * 0.050)))
        n_f = max(1, n_samples // win)
        blocks = arr[: n_f * win].reshape(n_f, win, n_ch)
        t_f = (np.arange(n_f) + 0.5) * (win / sr)
        rms_f = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(blocks**2, axis=(1, 2))), 1e-12)) + calibration_offset_db
        pk_f = 20.0 * np.log10(np.maximum(np.max(np.abs(blocks), axis=(1, 2)), 1e-12)) + calibration_offset_db
        crest_f = np.maximum(0.0, pk_f - rms_f)
        tp_dbtp, isp_cnt = compute_true_peak_dbtp(arr, oversample=4)

        axes[1].plot(t_f, pk_f, color="#ff7f0e", linewidth=1.0, label=f"Block Peak (global TP={tp_dbtp:+.2f} dBTP)")
        axes[1].plot(t_f, rms_f, color="#1f77b4", linewidth=1.2, label="50 ms RMS (dBFS)")
        axes[1].plot(t_f, crest_f - 40.0, color="#2ca02c", linewidth=0.9, alpha=0.75, label="Crest Factor (shifted -40 dB)")
        axes[1].axhline(0.0, color="#d62728", linestyle=":", linewidth=0.8)
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("Level (dBFS)")
        axes[1].set_title("Dynamics: RMS, Peak & Crest Factor Envelope", fontsize=10, fontweight="bold")
        axes[1].grid(True, alpha=0.25, linestyle="--")
        axes[1].legend(loc="lower right", fontsize=8)

        # Amplitude Distribution Histogram (log count catches quantization/clipping spikes!)
        axes[2].hist(arr[:, 0], bins=160, range=(-1.05, 1.05), color="#4c72b0", alpha=0.75, log=True, label="ch0")
        if n_ch >= 2:
            axes[2].hist(arr[:, 1], bins=160, range=(-1.05, 1.05), color="#dd8452", alpha=0.45, log=True, label="ch1")
        axes[2].set_xlabel("Sample Value")
        axes[2].set_ylabel("Count (log)")
        axes[2].set_title("Sample Amplitude Distribution (Log Count)", fontsize=10, fontweight="bold")
        axes[2].grid(True, alpha=0.25, linestyle="--")
        axes[2].legend(loc="upper right", fontsize=8)

        meta.update(
            {
                "rms_dbfs": round(linear_to_db(float(np.sqrt(np.mean(arr * arr)))) + calibration_offset_db, 2),
                "peak_dbfs": round(linear_to_db(float(np.max(np.abs(arr)))) + calibration_offset_db, 2),
                "true_peak_dbtp": round(tp_dbtp, 2),
                "inter_sample_over_count": isp_cnt,
            }
        )
        save_figure_with_signature(fig, output_png, tool_name=tool_name)
        return output_png, meta

    if ptype == "phase_lissajous":
        left = arr[:, 0]
        right = arr[:, 1] if n_ch >= 2 else arr[:, 0]
        fig = plt.figure(figsize=(13, 6.2), constrained_layout=True)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.35])
        ax_xy = fig.add_subplot(gs[:, 0])
        ax_corr = fig.add_subplot(gs[0, 1])
        ax_ms = fig.add_subplot(gs[1, 1])

        step = max(1, n_samples // 15000)
        ax_xy.scatter(left[::step], right[::step], s=1.5, alpha=0.25, color="#1f77b4")
        ax_xy.plot([-1, 1], [-1, 1], color="#2ca02c", linestyle=":", linewidth=0.9, label="+1 (Mono/In-phase)")
        ax_xy.plot([-1, 1], [1, -1], color="#d62728", linestyle=":", linewidth=0.9, label="-1 (Out-of-phase)")
        ax_xy.set_xlim(-1.05, 1.05)
        ax_xy.set_ylim(-1.05, 1.05)
        ax_xy.set_aspect("equal")
        ax_xy.set_xlabel("Left (ch0)")
        ax_xy.set_ylabel("Right (ch1)")
        ax_xy.set_title(f"{title} — Lissajous Phase Scope", fontsize=10.5, fontweight="bold")
        ax_xy.grid(True, alpha=0.25, linestyle="--")
        ax_xy.legend(loc="upper left", fontsize=7.5)

        win = max(64, int(round(sr * 0.050)))
        n_f = max(1, n_samples // win)
        l_blk = left[: n_f * win].reshape(n_f, win)
        r_blk = right[: n_f * win].reshape(n_f, win)
        t_f = (np.arange(n_f) + 0.5) * (win / sr)
        denom = np.sqrt(np.sum(l_blk**2, axis=1) * np.sum(r_blk**2, axis=1))
        corr = np.where(denom > 1e-12, np.sum(l_blk * r_blk, axis=1) / np.maximum(denom, 1e-12), 0.0)

        ax_corr.plot(t_f, corr, color="#9467bd", linewidth=1.2)
        ax_corr.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
        ax_corr.set_ylim(-1.08, 1.08)
        ax_corr.set_ylabel("L/R Correlation")
        ax_corr.set_title("Instantaneous L/R Phase Correlation (-1 .. +1)", fontsize=10, fontweight="bold")
        ax_corr.grid(True, alpha=0.25, linestyle="--")

        mid = 0.5 * (l_blk + r_blk)
        side = 0.5 * (l_blk - r_blk)
        mid_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(mid**2, axis=1)), 1e-12))
        side_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(side**2, axis=1)), 1e-12))
        ax_ms.plot(t_f, mid_db, color="#1f77b4", linewidth=1.1, label="Mid (L+R)/2")
        ax_ms.plot(t_f, side_db, color="#ff7f0e", linewidth=1.1, label="Side (L-R)/2")
        ax_ms.set_xlabel("Time (s)")
        ax_ms.set_ylabel("Level (dBFS)")
        ax_ms.set_title("Mid / Side Energy Balance", fontsize=10, fontweight="bold")
        ax_ms.grid(True, alpha=0.25, linestyle="--")
        ax_ms.legend(loc="lower right", fontsize=8)

        global_corr = float(
            np.dot(left, right) / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12)
        )
        meta.update({"global_lr_correlation": round(global_corr, 4)})
        save_figure_with_signature(fig, output_png, tool_name=tool_name)
        return output_png, meta

    if ptype == "imd_plot":
        imd_res = measure_imd(arr, sample_rate=sample_rate, mode=imd_mode, calibration_offset_db=calibration_offset_db)
        ch0 = imd_res["metrics"]["per_channel"][0]
        spec = compute_rfft_spectrum(arr[:, 0], sample_rate, window="bh7", remove_dc=True)
        mag_db = spec.mag_db + calibration_offset_db
        f1, f2 = float(ch0["f1_hz"]), float(ch0["f2_hz"])

        fig, axes = plt.subplots(2, 1, figsize=(13, 7.4), constrained_layout=True)
        # Top: Full audio band IMD overview
        m_all = (spec.freqs >= 20.0) & (spec.freqs <= min(sample_rate * 0.49, max(f2 * 1.25, 24000.0)))
        axes[0].plot(spec.freqs[m_all], mag_db[m_all], color="#1f77b4", linewidth=0.9)
        axes[0].set_title(
            f"{title} — {imd_mode.upper()} IMD = {imd_res['metrics']['imd_total_db']:.2f} dB "
            f"({imd_res['metrics']['imd_percent']:.5f}%)",
            fontsize=11,
            fontweight="bold",
        )
        axes[0].set_ylabel("Magnitude (dBFS)")
        axes[0].grid(True, alpha=0.25, linestyle="--")

        # Bottom: Zoom around upper tone & sidebands
        span = 3000.0 if imd_mode.lower() == "ccif" else max(400.0, 5.0 * f1)
        z_lo = max(20.0, min(f1, f2) - span) if imd_mode.lower() == "ccif" else max(20.0, f2 - span)
        z_hi = min(sample_rate * 0.49, f2 + span)
        mz = (spec.freqs >= z_lo) & (spec.freqs <= z_hi)
        axes[1].plot(spec.freqs[mz], mag_db[mz], color="#d62728", linewidth=1.0)
        axes[1].set_xlabel("Frequency (Hz)")
        axes[1].set_ylabel("Magnitude (dBFS)")
        axes[1].set_title(f"Zoomed Intermodulation Region ({z_lo:.0f} – {z_hi:.0f} Hz)", fontsize=10, fontweight="bold")
        axes[1].grid(True, alpha=0.25, linestyle="--")

        meta.update(imd_res["metrics"])
        save_figure_with_signature(fig, output_png, tool_name=tool_name)
        return output_png, meta

    if ptype == "modulator_dashboard":
        mod_res = measure_modulator_metrics(
            arr,
            sample_rate=sample_rate,
            expected_freq_hz=expected_freq_hz,
            calibration_offset_db=calibration_offset_db,
        )
        m = mod_res["metrics"]
        mod = m["modulator"]
        ch0_oob = mod["per_channel_oob"][0]
        spec = compute_rfft_spectrum(arr[:, 0], sample_rate, window="bh7", remove_dc=True)
        mag_db = spec.mag_db + calibration_offset_db

        fig = plt.figure(figsize=(13.5, 8.2), constrained_layout=True)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0])
        ax_wb = fig.add_subplot(gs[0, :])
        ax_ib = fig.add_subplot(gs[1, 0])
        ax_bars = fig.add_subplot(gs[1, 1])

        mw = (spec.freqs >= 20.0) & (spec.freqs <= sample_rate * 0.49)
        ax_wb.plot(spec.freqs[mw], mag_db[mw], color="#1f77b4", linewidth=0.75)
        ax_wb.set_xscale("log")
        ax_wb.axvline(20000.0, color="#00aacc", linestyle=":", linewidth=1.1, label="20 kHz")
        ax_wb.set_xlabel("Frequency (Hz, log)")
        ax_wb.set_ylabel("Magnitude (dBFS)")
        slope_str = (
            f" | Slope={mod['noise_shaping_slope_db_per_oct']:+.1f} dB/oct"
            if mod.get("noise_shaping_slope_db_per_oct") is not None
            else ""
        )
        ax_wb.set_title(
            f"{title} — SDM Wideband Spectrum (SINAD={m['sinad_db']:.2f} dB | ENOB={m['enob']:.2f}{slope_str})",
            fontsize=11,
            fontweight="bold",
        )
        ax_wb.grid(True, which="both", alpha=0.25, linestyle="--")
        ax_wb.legend(loc="upper right", fontsize=8)

        mib = (spec.freqs >= 20.0) & (spec.freqs <= min(24000.0, sample_rate * 0.49))
        ax_ib.plot(spec.freqs[mib] / 1000.0, mag_db[mib], color="#2ca02c", linewidth=0.85)
        ax_ib.set_xlabel("Frequency (kHz)")
        ax_ib.set_ylabel("Magnitude (dBFS)")
        ax_ib.set_title("In-Band Audio Zoom (0 – 24 kHz)", fontsize=10, fontweight="bold")
        ax_ib.grid(True, alpha=0.25, linestyle="--")

        oob_bands = ch0_oob.get("oob_bands", [])
        if oob_bands:
            labels = [f"{int(b['band_hz'][0] // 1000)}–{int(b['band_hz'][1] // 1000)}k" for b in oob_bands]
            vals = [b["psd_dbfs_per_hz"] for b in oob_bands]
            base = min(-180.0, min(vals) - 10.0)
            ax_bars.bar(labels, [v - base for v in vals], bottom=base, color="#9467bd", alpha=0.85)
            ax_bars.set_ylim(base, max(0.0, max(vals) + 10.0))
        ax_bars.set_ylabel("OOB PSD (dBFS/Hz)")
        ax_bars.set_title("Ultrasonic Noise-Shaping Band Density", fontsize=10, fontweight="bold")
        ax_bars.grid(True, axis="y", alpha=0.25, linestyle="--")

        meta.update({"sinad_db": m["sinad_db"], "enob": m["enob"], "modulator": mod})
        save_figure_with_signature(fig, output_png, tool_name=tool_name)
        return output_png, meta

    # Default: full_dashboard (2×2 engineering summary)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), constrained_layout=True)
    fig.suptitle(f"{title}  (fs={sample_rate} Hz | {n_ch}ch | {n_samples / sr:.2f}s)", fontsize=12, fontweight="bold")

    # (0,0) Waveform + RMS
    step = max(1, n_samples // 3000)
    t_ds = np.arange(0, n_samples, step) / sr
    for c in range(min(n_ch, 2)):
        axes[0, 0].plot(t_ds, arr[::step, c], linewidth=0.7, alpha=0.82, label=f"ch{c}")
    axes[0, 0].set_ylim(-1.08, 1.08)
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].set_title("Time-Domain Waveform", fontsize=10, fontweight="bold")
    axes[0, 0].grid(True, alpha=0.25, linestyle="--")
    axes[0, 0].legend(loc="upper right", fontsize=7.5)

    # (0,1) Calibrated BH7 Spectrum
    spec_1d = compute_rfft_spectrum(np.mean(arr, axis=1), sample_rate, window="bh7", remove_dc=True)
    m_sp = (spec_1d.freqs >= 20.0) & (spec_1d.freqs <= sample_rate * 0.49)
    axes[0, 1].plot(spec_1d.freqs[m_sp], spec_1d.mag_db[m_sp] + calibration_offset_db, linewidth=0.8, color="#1f77b4")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xlabel("Frequency (Hz, log)")
    axes[0, 1].set_ylabel("Magnitude (dBFS)")
    axes[0, 1].set_title("BH7 Magnitude Spectrum", fontsize=10, fontweight="bold")
    axes[0, 1].grid(True, which="both", alpha=0.25, linestyle="--")

    # (1,0) High-DR Spectrogram
    stft_sp = compute_spectrogram_data(arr, sample_rate, n_fft=4096, window="bh7", calibration_offset_db=calibration_offset_db)[0]
    vmin, vmax = resolve_db_range([stft_sp], "auto", 0.0)
    f_m = (stft_sp.freqs >= 20.0) & (stft_sp.freqs <= sample_rate * 0.5)
    mesh = axes[1, 0].pcolormesh(
        stft_sp.times,
        stft_sp.freqs[f_m],
        stft_sp.mag_db[f_m, :],
        shading="auto",
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Freq (Hz)")
    axes[1, 0].set_title(f"BH7 Spectrogram ({vmin:.0f}..{vmax:.0f} dBFS)", fontsize=10, fontweight="bold")
    fig.colorbar(mesh, ax=axes[1, 0], pad=0.02)

    # (1,1) Sample Distribution + Key Metrics
    axes[1, 1].hist(arr[:, 0], bins=120, range=(-1.05, 1.05), color="#4c72b0", alpha=0.8, log=True)
    axes[1, 1].set_xlabel("Sample Value")
    axes[1, 1].set_ylabel("Count (log)")
    axes[1, 1].set_title("Amplitude Histogram & Metrics", fontsize=10, fontweight="bold")
    axes[1, 1].grid(True, alpha=0.25, linestyle="--")

    tp_dbtp, isp_cnt = compute_true_peak_dbtp(arr, oversample=4)
    rms_db = round(linear_to_db(float(np.sqrt(np.mean(arr * arr)))) + calibration_offset_db, 2)
    pk_db = round(linear_to_db(float(np.max(np.abs(arr)))) + calibration_offset_db, 2)
    summary_txt = (
        f"RMS:   {rms_db:.2f} dBFS\n"
        f"Peak:  {pk_db:.2f} dBFS\n"
        f"TP:    {tp_dbtp:+.2f} dBTP\n"
        f"ISPs:  {isp_cnt}"
    )
    axes[1, 1].text(
        0.96,
        0.94,
        summary_txt,
        transform=axes[1, 1].transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        fontfamily="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fc", "edgecolor": "#8899aa", "alpha": 0.92},
    )

    meta.update({"rms_dbfs": rms_db, "peak_dbfs": pk_db, "true_peak_dbtp": round(tp_dbtp, 2), "isp_count": isp_cnt})
    save_figure_with_signature(fig, output_png, tool_name=tool_name)
    return output_png, meta


def render_freq_response_plot_png(
    plot_data: dict[str, Any],
    output_png: Path,
    title: str = "Log-Sweep Frequency Response (Farina Deconvolution)",
    passband_inset: bool = True,
    tool_name: str = "measure_frequency_response",
) -> Path:
    """Render Bode magnitude response (with checkpoint labels + passband zoom inset) & Farina IR."""
    freqs: np.ndarray = plot_data["freqs"]
    rel_db: np.ndarray = plot_data["rel_db"]
    target_db: np.ndarray | None = plot_data.get("target_db")
    ir: np.ndarray = plot_data["ir"]
    sr = int(plot_data["sample_rate"])
    f_start = float(plot_data["f_start_hz"])
    f_end = float(plot_data["f_end_hz"])
    checkpoints: list[dict[str, float]] = plot_data.get("checkpoints", [])

    fig = plt.figure(figsize=(13.5, 7.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.65, 1.0])
    ax_fr = fig.add_subplot(gs[0])
    ax_ir = fig.add_subplot(gs[1])

    mask = (freqs >= max(f_start, 10.0)) & (freqs <= f_end)
    ax_fr.plot(freqs[mask], rel_db[mask], color="#1f77b4", linewidth=1.5, label="Measured |H(f)|")
    if target_db is not None:
        ax_fr.plot(freqs[mask], target_db[mask], color="#d62728", linestyle="--", linewidth=1.2, label="Analytical Target")
    ax_fr.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    ax_fr.axhline(-3.0, color="#ff7f0e", linestyle=":", linewidth=0.9, label="-3 dB reference")
    if f_end > 22000.0:
        ax_fr.axvline(20000.0, color="#00aacc", linestyle=":", linewidth=1.0, label="20 kHz")

    if checkpoints:
        cp_f = [c["freq_hz"] for c in checkpoints]
        cp_d = [c.get("measured_db", c["deviation_db"]) if target_db is not None else c["deviation_db"] for c in checkpoints]
        ax_fr.scatter(cp_f, cp_d, color="#d62728", s=34, zorder=5, label="Checkpoints")
        # Annotate key checkpoints (20 Hz, 1 kHz, 20 kHz, 40 kHz, 80 kHz, 160 kHz or up to 8 evenly spaced)
        key_set = {20.0, 1000.0, 10000.0, 20000.0, 24000.0, 40000.0, 80000.0, 160000.0}
        annotated = [c for c in checkpoints if c["freq_hz"] in key_set] or checkpoints[:8]
        for c in annotated:
            fc, dv = c["freq_hz"], c["deviation_db"]
            lbl = f"{fc / 1000:g}k" if fc >= 1000 else f"{fc:g}Hz"
            ax_fr.annotate(
                f"{lbl}\n{dv:+.2f} dB",
                xy=(fc, dv),
                xytext=(0, -24 if dv > -6.0 else 10),
                textcoords="offset points",
                ha="center",
                fontsize=7.3,
                color="#b31b1b",
                fontweight="bold",
            )

    ax_fr.set_xscale("log")
    ax_fr.set_xlim(max(f_start, 10.0), f_end)
    min_db = float(np.min(rel_db[mask])) if np.any(mask) else -60.0
    ax_fr.set_ylim(max(-135.0, min(-12.0, min_db - 8.0)), 6.0)
    ax_fr.set_xlabel("Frequency (Hz, log)")
    ax_fr.set_ylabel("Magnitude Deviation (dB)")
    ax_fr.set_title(f"{title}  (fs={sr} Hz | {f_start:g}–{f_end:g} Hz)", fontsize=11.5, fontweight="bold")
    ax_fr.grid(True, which="both", alpha=0.25, linestyle="--")
    ax_fr.legend(loc="lower left", fontsize=8, framealpha=0.9)

    if passband_inset and f_end >= 20000.0:
        ax_in = ax_fr.inset_axes([0.06, 0.22, 0.36, 0.34])
        pb = (freqs >= 20.0) & (freqs <= 20000.0)
        if np.any(pb):
            ax_in.plot(freqs[pb] / 1000.0, rel_db[pb], color="#1f77b4", linewidth=1.1)
            ax_in.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
            pb_span = max(0.5, min(6.0, float(np.max(np.abs(rel_db[pb]))) * 1.35))
            ax_in.set_xlim(0.0, 20.5)
            ax_in.set_ylim(-pb_span, pb_span)
            ax_in.set_title(f"Passband Zoom 0–20 kHz (±{pb_span:.1f} dB)", fontsize=7.5, fontweight="bold")
            ax_in.set_xlabel("kHz", fontsize=7)
            ax_in.set_ylabel("Δ dB", fontsize=7)
            ax_in.tick_params(labelsize=6.5)
            ax_in.grid(True, alpha=0.3, linestyle=":")

    # Bottom panel: Impulse response around peak (±8 ms)
    pk = int(np.argmax(np.abs(ir)))
    half_ms = 8.0
    half_n = min(ir.shape[0] // 2, max(16, int(round(sr * half_ms / 1000.0))))
    i0 = max(0, pk - half_n)
    i1 = min(ir.shape[0], pk + half_n)
    t_ms = (np.arange(i0, i1, dtype=np.float64) - pk) * (1000.0 / float(sr))
    ir_norm = ir[i0:i1] / max(float(np.max(np.abs(ir))), 1e-12)
    ax_ir.plot(t_ms, ir_norm, color="#2ca02c", linewidth=1.0)
    ax_ir.axvline(0.0, color="#d62728", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_ir.set_xlabel("Time Relative to IR Peak (ms)")
    ax_ir.set_ylabel("Normalized IR")
    ax_ir.set_title("Deconvolved Linear Impulse Response (±8 ms)", fontsize=10, fontweight="bold")
    ax_ir.grid(True, alpha=0.25, linestyle="--")

    return save_figure_with_signature(fig, output_png, tool_name=tool_name)
