"""Parallel matrix DSP regression runner (`run_batch_dsp_suite`).

Executes up to 64 audio test items concurrently across Apple Silicon P-cores via
ProcessPoolExecutor and returns a compact tabular summary + detailed anomaly
diagnostics only for failed items (keeping LLM context compact).
"""

from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from sdm_lab_audio_mcp.audio.capture import (
    LabState,
    load_audio_file,
    load_audio_file_with_meta,
    load_audio_for_glitch_audit,
)
from sdm_lab_audio_mcp.dsp.bit_audit import audit_pcm_wav_file
from sdm_lab_audio_mcp.dsp.dynamics import measure_dynamics_and_lufs
from sdm_lab_audio_mcp.dsp.filter_char import characterize_oversampler_filter
from sdm_lab_audio_mcp.dsp.freq_response import measure_log_sweep_response
from sdm_lab_audio_mcp.dsp.glitches import detect_glitches
from sdm_lab_audio_mcp.dsp.grid_check import verify_sample_rate_grid
from sdm_lab_audio_mcp.dsp.metrics import (
    measure_imd,
    measure_modulator_metrics,
    measure_sine_metrics,
)
from sdm_lab_audio_mcp.dsp.transitions import analyze_live_transitions_signal
from sdm_lab_audio_mcp.models import Anomaly, ErrorDetail, LabResponse


def _run_single_batch_item(item: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker executing selected DSP checks on one audio file."""
    wav_path = str(item["wav_path"])
    item_id = str(item.get("id") or Path(wav_path).stem)
    checks = [str(c).lower().strip() for c in (item.get("checks") or ["modulator", "glitches", "grid"])]
    expected_freq = item.get("expected_freq_hz", 997.0)

    row: dict[str, Any] = {
        "id": item_id,
        "sr": 0,
        "encoding": "unknown",
        "sinad_db": None,
        "thd_db": None,
        "max_d2": None,
        "glitches": None,
        "grid_ppm": None,
        "status": "ok",
    }
    anoms_out: list[dict[str, Any]] = []
    details_out: dict[str, Any] = {}

    try:
        # Load once for all signal-based checks
        need_glitch = "glitches" in checks
        if need_glitch:
            samples, sr, enc, dop_raw_i32, dop_pcm_sr = load_audio_for_glitch_audit(wav_path)
        else:
            samples, sr, enc = load_audio_file_with_meta(wav_path)
            dop_raw_i32, dop_pcm_sr = None, None

        row["sr"] = int(sr)
        row["encoding"] = enc

        for chk in checks:
            if chk == "sine":
                res = measure_sine_metrics(samples, sample_rate=sr, expected_freq_hz=expected_freq)
                row["sinad_db"] = res["metrics"]["sinad_db"]
                row["thd_db"] = res["metrics"]["thd_db"]
                details_out["sine"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "modulator":
                res = measure_modulator_metrics(
                    samples,
                    sample_rate=sr,
                    expected_freq_hz=expected_freq,
                    detected_encoding=enc,
                )
                row["sinad_db"] = res["metrics"]["sinad_db"]
                row["thd_db"] = res["metrics"]["thd_db"]
                details_out["modulator"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "glitches":
                res = detect_glitches(
                    samples,
                    sample_rate=sr,
                    detected_encoding=enc,
                    dop_raw_int32=dop_raw_i32,
                    dop_pcm_sample_rate=dop_pcm_sr,
                )
                row["max_d2"] = res["metrics"]["max_abs_d2"]
                row["glitches"] = res["metrics"]["total_glitches"]
                details_out["glitches"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "grid":
                res = verify_sample_rate_grid(
                    samples,
                    sample_rate=sr,
                    expected_freq_hz=float(expected_freq or 997.0),
                    source_grid_hz=item.get("source_grid_hz"),
                )
                row["grid_ppm"] = res["metrics"]["ppm_error"]
                details_out["grid"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
                if not res["metrics"].get("grid_passed", True):
                    row["status"] = "fail"
            elif chk == "dynamics":
                in_sig = in_sr = None
                if item.get("input_wav_path"):
                    in_sig, in_sr = load_audio_file(str(item["input_wav_path"]))
                res = measure_dynamics_and_lufs(
                    samples,
                    sample_rate=sr,
                    input_signal=in_sig,
                    input_sample_rate=in_sr,
                )
                row["lufs"] = res["metrics"]["integrated_lufs"]
                row["true_peak_dbtp"] = res["metrics"]["true_peak_16x_dbtp"]
                details_out["dynamics"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "bit_audit":
                res = audit_pcm_wav_file(
                    wav_path,
                    reference_wav_path=item.get("reference_wav_path"),
                    expected_bit_depth=item.get("expected_bit_depth"),
                )
                row["effective_bits"] = res["metrics"]["effective_bit_depth"]
                details_out["bit_audit"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "filter":
                ref_sig = ref_sr = None
                if item.get("reference_wav_path"):
                    ref_sig, ref_sr = load_audio_file(str(item["reference_wav_path"]))
                res = characterize_oversampler_filter(
                    samples,
                    sample_rate=sr,
                    input_sample_rate=item.get("input_sample_rate"),
                    mode=str(item.get("filter_mode", "auto")),
                    reference_signal=ref_sig,
                    reference_sample_rate=ref_sr,
                )
                row["phase_type"] = res["metrics"]["phase_type"]
                details_out["filter"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "transitions":
                res = analyze_live_transitions_signal(
                    samples,
                    sample_rate=sr,
                    transition_timestamps_s=item.get("transition_timestamps_s"),
                    expected_freq_hz=expected_freq,
                )
                details_out["transitions"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "imd":
                res = measure_imd(samples, sample_rate=sr, mode=str(item.get("imd_mode", "ccif")))
                details_out["imd"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            elif chk == "freq_response":
                ref_sig = ref_sr = None
                if item.get("reference_wav_path"):
                    ref_sig, ref_sr = load_audio_file(str(item["reference_wav_path"]))
                res = measure_log_sweep_response(
                    samples,
                    sample_rate=sr,
                    reference_signal=ref_sig,
                    reference_sample_rate=ref_sr,
                    expected_biquads=item.get("expected_biquads"),
                    target_curve_hz_db=item.get("target_curve_hz_db"),
                )
                details_out["freq_response"] = res["metrics"]
                anoms_out.extend(a.model_dump() for a in res["anomalies"])
            else:
                raise ValueError(f"Unsupported batch check '{chk}'.")

        # Determine item status from collected anomalies
        if any(a.get("severity") == "critical" for a in anoms_out) or row["status"] == "fail":
            row["status"] = "fail"
        elif any(a.get("severity") == "warn" for a in anoms_out):
            row["status"] = "warn"
        else:
            row["status"] = "ok"

        row["anomaly_count"] = len(anoms_out)
        return {
            "row": row,
            "anomalies": anoms_out,
            "details": details_out,
            "error": None,
        }
    except Exception as exc:
        row["status"] = "error"
        row["anomaly_count"] = 1
        return {
            "row": row,
            "anomalies": [
                {
                    "kind": "batch_item_error",
                    "severity": "critical",
                    "probe_id": item_id,
                    "details": f"Batch item '{item_id}' failed: {exc}",
                }
            ],
            "details": {},
            "error": str(exc),
        }


def register_batch_tools(mcp: Any, state: LabState) -> None:
    """Register `run_batch_dsp_suite` parallel matrix DSP runner."""

    @mcp.tool()
    def run_batch_dsp_suite(
        items: list[dict[str, Any]],
        max_workers: int = 8,
        return_full_metrics_only_on_fail: bool = True,
    ) -> LabResponse:
        """Run a parallel batch DSP regression matrix (up to 64 files via ProcessPoolExecutor) and return a compact summary table + full details on failures.

        Each item dict accepts: `id`, `wav_path`, `checks` (subset of 'modulator', 'sine', 'glitches',
        'grid', 'dynamics', 'bit_audit', 'filter', 'transitions', 'imd', 'freq_response'), plus
        optional `expected_freq_hz`, `reference_wav_path`, `input_wav_path`, `expected_biquads`,
        `expected_bit_depth`, `transition_timestamps_s`, `input_sample_rate`.
        """
        p = state.active_profile
        if not items:
            return LabResponse(
                status="error",
                profile=p.name,
                backend="multi_probe",
                sample_rate=p.sample_rate,
                source_mode=p.source_mode,
                metrics={},
                anomalies=[],
                error=ErrorDetail(code="EMPTY_BATCH", message="items list must not be empty."),
            )
        if len(items) > 64:
            return LabResponse(
                status="error",
                profile=p.name,
                backend="multi_probe",
                sample_rate=p.sample_rate,
                source_mode=p.source_mode,
                metrics={},
                anomalies=[],
                error=ErrorDetail(
                    code="BATCH_TOO_LARGE",
                    message=f"Maximum 64 items per batch call (got {len(items)}). Split into chunks of <= 64.",
                ),
            )

        t0 = time.monotonic()
        workers = min(max(1, int(max_workers)), len(items), max(1, os.cpu_count() or 4))

        if workers <= 1 or len(items) == 1:
            raw_results = [_run_single_batch_item(it) for it in items]
        else:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
                raw_results = list(ex.map(_run_single_batch_item, items))

        elapsed_s = round(time.monotonic() - t0, 3)

        summary_table: list[dict[str, Any]] = []
        detailed_items: dict[str, Any] = {}
        top_anomalies: list[Anomaly] = []
        passed = warn_c = fail_c = err_c = 0
        max_sr = p.sample_rate

        for res in raw_results:
            row = res["row"]
            summary_table.append(row)
            st = row["status"]
            max_sr = max(max_sr, int(row.get("sr") or 0))
            if st == "ok":
                passed += 1
            elif st == "warn":
                warn_c += 1
            elif st == "fail":
                fail_c += 1
            else:
                err_c += 1

            item_id = row["id"]
            if (not return_full_metrics_only_on_fail) or st in ("fail", "error", "warn"):
                detailed_items[item_id] = {
                    "status": st,
                    "error": res["error"],
                    "anomalies": res["anomalies"][:10],
                    "details": res["details"] if st in ("fail", "error") or not return_full_metrics_only_on_fail else None,
                }

            for adict in res["anomalies"]:
                if len(top_anomalies) < 32:
                    a_obj = Anomaly.model_validate(adict)
                    a_obj.probe_id = item_id
                    top_anomalies.append(a_obj)

        overall: Any = "fail" if (fail_c > 0 or err_c > 0) else ("warn" if warn_c > 0 else "ok")
        return LabResponse(
            status=overall,
            profile=p.name,
            backend="multi_probe",
            sample_rate=max_sr,
            source_mode=p.source_mode,
            metrics={
                "total_items": len(items),
                "passed_count": passed,
                "warn_count": warn_c,
                "fail_count": fail_c,
                "error_count": err_c,
                "workers_used": workers,
                "elapsed_s": elapsed_s,
                "return_full_metrics_only_on_fail": return_full_metrics_only_on_fail,
                "summary_table": summary_table,
                "item_details": detailed_items,
            },
            anomalies=top_anomalies,
            artifact_path=None,
        )
