"""Example 4: SDM Lab Audio MCP v0.4.0 Showcase (offline synthetic run).

Exercises the v0.4.0 engineering workflow end-to-end:
1. Reference stimulus synthesis (`inter_sample_peak`, `clipped_master`, `bandlimited_white_noise`)
2. 2D Time x Frequency Matrix catching a 4 ms transient burst hidden by global averaging
3. Live transition diagnostics (`phase_jump_deg`, `group_delay_jump_samples`, `gain_step_db`)
4. Cross-sample-rate 48 kHz Ref -> 768 kHz DUT Frequency Response + RBJ RoomEQ verification
5. 20-bit R2R LSB zero-mask & Bit-Exact Identity verification
6. ITU-R BS.1770-4 LUFS, 16x True Peak, & clipped plateau counts
7. Linear-Phase vs Minimum-Phase oversampler filter passport
8. Parallel `run_batch_dsp_suite` regression runner & SDMP v1 C11 header export

Run with:
    uv run python examples/04_roadmap_v2_showcase.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import firwin, lfilter, minimum_phase, resample_poly

from sdm_lab_audio_mcp.audio.generator import generate_log_sweep, generate_sine
from sdm_lab_audio_mcp.dsp.freq_response import compute_rbj_biquad_coeffs
from sdm_lab_audio_mcp.server import create_server


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="sdm_v04_demo_") as tmp:
        root = Path(tmp)
        mcp, _ = create_server(artifact_dir=root / "artifacts")
        tools = {k: v.fn for k, v in mcp._tool_manager._tools.items()}

        # 1. Reference stimuli
        r_isp = tools["generate_reference_stimulus"](
            preset="inter_sample_peak", sample_rate=48000, duration_s=0.5, bit_format="float64", target_dbtp=3.5
        )
        print(
            f"[1] ISP Stimulus: sample_peak={r_isp.metrics['sample_peak_dbfs']:+.2f} dBFS | "
            f"16x True Peak={r_isp.metrics['measured_true_peak_16x_dbtp']:+.2f} dBTP"
        )

        # 2. 2D Time x Band matrix catching a 4 ms 65 kHz burst at t = 0.75 s
        sr_hf = 192000
        sig_burst = generate_sine(997.0, 1.5, sr_hf, amplitude_dbfs=-6.0, channels=2)
        i0 = int(round(0.75 * sr_hf))
        nb = int(round(0.004 * sr_hf))
        tb = np.arange(nb, dtype=np.float64) / float(sr_hf)
        sig_burst[i0 : i0 + nb, :] += (0.05 * np.sin(2.0 * np.pi * 65000.0 * tb) * np.hanning(nb))[:, np.newaxis]
        burst_wav = root / "burst.wav"
        sf.write(str(burst_wav), sig_burst.astype(np.float32), sr_hf, subtype="FLOAT")
        r_tf = tools["query_time_frequency_matrix"](wav_path=str(burst_wav), step_ms=100.0, expected_freq_hz=997.0)
        top_burst = r_tf.metrics["temporal_anomalies"][0]
        print(
            f"[2] 2D TF Matrix ({r_tf.metrics['time_steps']}x{r_tf.metrics['band_count']}): "
            f"caught {top_burst['band']} burst @ {top_burst['t_start_s']:.3f}s (+{top_burst['delta_db']:.1f} dB)"
        )

        # 3. Live transition audit (4-sample delay bypass @ 0.5 s)
        sr_48 = 48000
        t48 = np.arange(sr_48, dtype=np.float64) / float(sr_48)
        x_tr = 0.25 * np.sin(2.0 * np.pi * 997.0 * t48)
        x_tr[sr_48 // 2 :] = 0.25 * np.sin(2.0 * np.pi * 997.0 * (t48[sr_48 // 2 :] + 4.0 / sr_48))
        tr_wav = root / "transition.wav"
        sf.write(str(tr_wav), np.column_stack([x_tr, x_tr]).astype(np.float32), sr_48, subtype="FLOAT")
        r_tr = tools["analyze_live_transitions"](wav_path=str(tr_wav), transition_timestamps_s=[0.5], expected_freq_hz=997.0)
        tr0 = r_tr.metrics["transitions"][0]
        print(
            f"[3] Live Transition @ 0.50s: phase_jump={tr0['phase_jump_deg']:+.2f} deg | "
            f"gd_jump={tr0['group_delay_jump_samples']:+.2f} samples | flags={tr0['flags']}"
        )

        # 4. Cross-rate 48k -> 768k Frequency Response + RBJ RoomEQ verification
        ref_sw = generate_log_sweep(1.2, sr_48, 20.0, 20000.0, amplitude_dbfs=-6.0, channels=2)
        biquads = [{"type": "peaking", "freq_hz": 1000.0, "gain_db": -4.5, "q": 2.0, "sample_rate": sr_48}]
        b_eq, a_eq, _ = compute_rbj_biquad_coeffs(biquads[0], default_sample_rate=sr_48)
        eq_sw = lfilter(b_eq, a_eq, ref_sw, axis=0)
        os_taps = firwin(1025, cutoff=22000.0, fs=768000.0, window=("kaiser", 12.0))
        dut_768 = resample_poly(eq_sw, 16, 1, axis=0, window=os_taps)
        ref_wav = root / "ref_48k.wav"
        dut_wav = root / "dut_768k.wav"
        sf.write(str(ref_wav), ref_sw, sr_48, subtype="DOUBLE")
        sf.write(str(dut_wav), dut_768.astype(np.float32), 768000, subtype="FLOAT")
        r_fr = tools["measure_frequency_response"](
            wav_path=str(dut_wav),
            reference_wav_path=str(ref_wav),
            f_start_hz=20.0,
            f_end_hz=20000.0,
            expected_biquads=biquads,
            render_plot=False,
        )
        print(
            f"[4] Cross-Rate 48k->768k RoomEQ FR: status={r_fr.status} | "
            f"max_target_error={r_fr.metrics['max_target_error_db']:.4f} dB | "
            f"GD={r_fr.metrics['group_delay_ms_mean']:.3f} ms"
        )

        # 5. 20-bit R2R LSB zero-mask + Bit-Exact audit
        s_r2r = generate_sine(997.0, 0.25, sr_48, amplitude_dbfs=-1.0, channels=2)
        i32_20 = (np.round(s_r2r * (2**31 - 1)).astype(np.int32).view(np.uint32) & np.uint32(0xFFFFF000)).view(np.int32)
        r2r_wav = root / "r2r_20bit.wav"
        sf.write(str(r2r_wav), i32_20, sr_48, subtype="PCM_32")
        r_bit = tools["audit_pcm_bit_activity"](wav_path=str(r2r_wav), reference_wav_path=str(r2r_wav), expected_bit_depth=20)
        print(
            f"[5] PCM Bit Audit: effective={r_bit.metrics['effective_bit_depth']}-bit | "
            f"lsb_zero_mask={r_bit.metrics['lsb_zero_mask_bits']} | "
            f"bit_exact={r_bit.metrics['bit_exact_comparison']['bit_exact']}"
        )

        # 6. BS.1770 LUFS + 16x True Peak + clipped plateaus
        r_cm = tools["generate_reference_stimulus"](preset="clipped_master", sample_rate=sr_48, duration_s=1.0, drive_db=8.0)
        r_dyn = tools["measure_dynamics_lufs_isp"](wav_path=r_cm.metrics["wav_path"])
        print(
            f"[6] Dynamics: LUFS={r_dyn.metrics['integrated_lufs']:.2f} | "
            f"16x TP={r_dyn.metrics['true_peak_16x_dbtp']:+.2f} dBTP | "
            f"DR={r_dyn.metrics['dr_tt_score']:.1f} | plateaus={r_dyn.metrics['clipped_plateau_runs']}"
        )

        # 7. Linear vs Minimum-Phase oversampler filter passport
        t_lin = firwin(255, cutoff=22000.0, fs=192000.0, window=("kaiser", 10.0))
        t_min = minimum_phase(t_lin, method="homomorphic")
        for label, taps in (("Linear", t_lin), ("MinPhase", t_min)):
            ir = np.zeros((8192, 2), dtype=np.float64)
            ir[1000 : 1000 + taps.size, :] = taps[:, np.newaxis]
            fp = root / f"ir_{label}.wav"
            sf.write(str(fp), ir, 192000, subtype="DOUBLE")
            rf = tools["measure_oversampler_filter"](wav_path=str(fp), input_sample_rate=48000, mode="impulse")
            print(
                f"[7] Filter Passport ({label}): phase={rf.metrics['phase_type']} | "
                f"pre_ring={rf.metrics['pre_ringing_energy_ratio_db']:.1f} dB | "
                f"stopband={rf.metrics['stopband_worst_image_db']:.1f} dB"
            )

        # 8. Parallel batch regression suite + SDMP v1 C11 template
        r_batch = tools["run_batch_dsp_suite"](
            items=[
                {"id": "r2r_20bit", "wav_path": str(r2r_wav), "checks": ["modulator", "glitches", "bit_audit"], "expected_bit_depth": 20},
                {"id": "clipped_master", "wav_path": r_cm.metrics["wav_path"], "checks": ["dynamics"]},
            ],
            max_workers=2,
        )
        r_tpl = tools["export_sdmp_header_template"](language="c")
        print(
            f"[8] Batch Suite ({r_batch.metrics['elapsed_s']}s): {r_batch.metrics['passed_count']}/{r_batch.metrics['total_items']} passed | "
            f"SDMP template: {r_tpl.metrics['recommended_filename']} ({r_tpl.metrics['header_size_bytes']} B)"
        )


if __name__ == "__main__":
    main()
