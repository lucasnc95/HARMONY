"""Pure-stdlib Colab session audit gate for HARMONY Pre-Cluster Validation.

Issue #36: inventory the current Colab session, run OpenCL-only microbenchmarks,
and emit ``session_profile.json`` with robust dispersion, named heuristics, and
a GO/WARN/NO-GO verdict. No PyTorch/CUDA runtime dependency is introduced:
CUDA/GPU facts are inventoried with command-line probes, while all transfer and
launch microbenchmarks use OpenCL APIs (via a caller-provided OpenCL probe or
``--microbench-json`` fixture). MPS is detected/recorded only -- never enabled
or required.

The module is importable from a Colab cell::

    import sys; sys.path.insert(0, "colab")
    import session_audit as sa
    profile = sa.run_audit(allow_warn=False, strict=False)

and callable from the shell via ``colab/session_audit.sh``. Hardware and tool
probes are injectable through CLI options and environment variables, so tests
can run hermetically on a CPU-only host with fixture JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

COLAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = COLAB_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

SCHEMA_VERSION = "1.0"
PROFILE_NAME = "session_profile.json"
PREVIOUS_PROFILE_NAME = "previous_session_profile.json"

# ---------------------------------------------------------------------------
# Named heuristic thresholds (non-causal guidance, see CODING_STANDARDS.md).
# These classify observed dispersion/drift only; they do not explain causes.
# ---------------------------------------------------------------------------
HEURISTIC_WARN_CV = 0.10
HEURISTIC_WARN_DRIFT_RATIO = 1.30
HEURISTIC_WARN_P95_MEDIAN_RATIO = 1.50
HEURISTIC_WARN_MEDIAN_P05_RATIO = HEURISTIC_WARN_P95_MEDIAN_RATIO
HEURISTIC_WARN_MAD_MEDIAN_RATIO = 0.25
HEURISTIC_MIN_SAMPLES = 5
HEURISTIC_MIN_DRIFT_SAMPLES = 6

# Explicit metric polarity for unambiguous interpretation (non-causal).
HEURISTIC_METRIC_POLARITY: Dict[str, str] = {
    "h2d_common_bytes_per_s": "higher_is_better",
    "d2h_common_bytes_per_s": "higher_is_better",
    "h2d_pinned_bytes_per_s": "higher_is_better",
    "d2h_pinned_bytes_per_s": "higher_is_better",
    "kernel_launch_us": "lower_is_better",
    "kernel_sync_us": "lower_is_better",
    "host_memcpy_bytes_per_s": "higher_is_better",
    "local_fs_write_bytes_per_s": "higher_is_better",
    "local_fs_read_bytes_per_s": "higher_is_better",
}

# Injectable probe commands (env vars override defaults; CLI JSON bypasses probes).
NVIDIA_SMI_ENV = "HARMONY_NVIDIA_SMI"
CLINFO_ENV = "HARMONY_CLINFO"
MPICC_ENV = "HARMONY_MPICC"
MPIRUN_ENV = "HARMONY_MPIRUN"
OPENCL_PROBE_ENV = "HARMONY_OPENCL_PROBE"
OPENCL_DEVICE_TYPE_ENV = "HARMONY_OPENCL_DEVICE_TYPE"
PROBE_TIMEOUT_S_ENV = "HARMONY_SESSION_AUDIT_PROBE_TIMEOUT_S"

# Microbenchmark keys are fixed so a profile diff can compare like-for-like.
MICROBENCH_KEYS: Tuple[str, ...] = (
    "h2d_common_bytes_per_s",
    "d2h_common_bytes_per_s",
    "h2d_pinned_bytes_per_s",
    "d2h_pinned_bytes_per_s",
    "kernel_launch_us",
    "kernel_sync_us",
    "host_memcpy_bytes_per_s",
    "local_fs_write_bytes_per_s",
    "local_fs_read_bytes_per_s",
)


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Linear-interpolation percentile of an already sorted sequence."""
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * fraction
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    weight = pos - lo
    return float(sorted_values[lo]) * (1.0 - weight) + float(sorted_values[hi]) * weight


def compute_dispersion(samples: Sequence[float]) -> Dict[str, Any]:
    """Return robust dispersion stats. When n < 5, only median/min/max/n are populated."""
    values = [float(v) for v in samples if v is not None]
    n = len(values)
    result: Dict[str, Any] = {
        "n": n,
        "stats_limited": n < HEURISTIC_MIN_SAMPLES,
        "median": None,
        "mad": None,
        "iqr": None,
        "p05": None,
        "p95": None,
        "min": None,
        "max": None,
        "cv": None,
    }
    if n == 0:
        return result
    ordered = sorted(values)
    median = float(statistics.median(ordered))
    result.update({
        "median": median,
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    })
    if n >= HEURISTIC_MIN_SAMPLES:
        mad = float(statistics.median([abs(v - median) for v in ordered]))
        result["mad"] = mad
        try:
            mean = statistics.fmean(ordered)
        except (AttributeError, TypeError):  # pragma: no cover - old Python fallback
            mean = float(statistics.mean(ordered))
        if mean > 0.0:
            stdev = statistics.stdev(ordered)
            result["cv"] = float(stdev / mean)
        result["iqr"] = float(_percentile(ordered, 0.75) - _percentile(ordered, 0.25))
        result["p05"] = float(_percentile(ordered, 0.05))
        result["p95"] = float(_percentile(ordered, 0.95))
    return result


def _micro_stats(microbenchmarks: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Extract stats from a raw microbenchmark result or precomputed stats."""
    stats: Dict[str, Dict[str, Any]] = {}
    for key in MICROBENCH_KEYS:
        entry = microbenchmarks.get(key)
        if not isinstance(entry, dict):
            continue
        if "stats" in entry and isinstance(entry["stats"], dict):
            stats[key] = dict(entry["stats"])
        elif "samples" in entry:
            stats[key] = compute_dispersion(entry["samples"])
    return stats


def _drift_ratio(samples: Sequence[float]) -> Optional[float]:
    """Bidirectional drift ratio between first-half and second-half medians (>= 1.0).

    Returns math.inf when one half collapses to <= 0.0 while the other is > 0.0
    so severe throughput collapse is surfaced rather than silently ignored.
    """
    values = [float(v) for v in samples if v is not None]
    if len(values) < HEURISTIC_MIN_DRIFT_SAMPLES:
        return None
    mid = len(values) // 2
    first = statistics.median(values[:mid])
    second = statistics.median(values[mid:])
    if first <= 0.0 and second <= 0.0:
        return None
    if first <= 0.0 or second <= 0.0:
        return math.inf
    return float(max(second / first, first / second))


def _cpu_probe_block(microbenchmarks: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Return (available, block_or_none, reason) for optional nested OpenCL CPU probe."""
    cpu = microbenchmarks.get("cpu")
    if not isinstance(cpu, dict):
        return False, None, "no OpenCL CPU probe data present"
    if cpu.get("available") is False:
        return False, None, str(cpu.get("reason") or "no OpenCL CPU device detected")
    if cpu.get("primary") is True:
        return True, None, "probed as primary device"
    has_samples = any(
        isinstance(cpu.get(k), dict) and ("samples" in cpu[k] or "stats" in cpu[k])
        for k in MICROBENCH_KEYS
    )
    if has_samples or cpu.get("available") is True:
        return True, cpu, ""
    return False, None, str(cpu.get("reason") or "no OpenCL CPU device detected")


def _drift_direction(samples: Sequence[float]) -> Optional[str]:
    values = [float(v) for v in samples if v is not None]
    if len(values) < HEURISTIC_MIN_DRIFT_SAMPLES:
        return None
    mid = len(values) // 2
    first = statistics.median(values[:mid])
    second = statistics.median(values[mid:])
    if first <= 0.0 and second <= 0.0:
        return None
    if second <= 0.0:
        return "collapsed_to_zero"
    if first <= 0.0:
        return "from_zero"
    return "upward" if second >= first else "downward"


def _hard_failures(inventory: Dict[str, Any], microbenchmarks: Dict[str, Any]) -> List[str]:
    """Hard failures: no GPU, no OpenCL GPU device, no MPI, or missing tooling."""
    reasons: List[str] = []
    gpu = inventory.get("gpu") or {}
    if int(gpu.get("count", 0) or 0) <= 0:
        reasons.append("HARD FAILURE: no GPU detected by nvidia-smi")
    opencl = inventory.get("opencl") or {}
    if not opencl.get("available", False):
        reasons.append("HARD FAILURE: OpenCL tooling/ICD unavailable (clinfo)")
    platforms = opencl.get("platforms") or []
    gpu_devices = opencl.get("gpu_devices")
    if gpu_devices is None:
        gpu_devices = [
            d for p in platforms if isinstance(p, dict)
            for d in (p.get("devices") or [])
            if isinstance(d, dict) and str(d.get("type", "")).upper() == "GPU"
        ]
    if not gpu_devices:
        reasons.append("HARD FAILURE: no OpenCL GPU device detected (CPU-only fallback)")
    mpi = inventory.get("mpi") or {}
    if not mpi.get("available", False):
        reasons.append("HARD FAILURE: MPI toolchain unavailable")
    tooling = inventory.get("tooling") or {}
    if any(tooling.get(k) is False for k in ("python", "clinfo", "nvidia_smi")):
        reasons.append("HARD FAILURE: tooling-critical probe failed; see inventory.tooling")
    meta = microbenchmarks.get("meta") or {}
    if meta.get("fatal_error"):
        reasons.append(f"HARD FAILURE: microbenchmark tooling: {meta['fatal_error']}")
    return reasons


def _named_heuristics(
    stats: Dict[str, Dict[str, Any]],
    microbenchmarks: Dict[str, Any],
) -> Dict[str, Any]:
    """Build explicit HEURISTIC_* values (all keys prefixed by convention)."""
    heuristics: Dict[str, Any] = {}
    for key, stat in stats.items():
        suffix = key.upper()
        heuristics[f"HEURISTIC_{suffix}_MEDIAN"] = stat.get("median")
        heuristics[f"HEURISTIC_{suffix}_MAD"] = stat.get("mad")
        heuristics[f"HEURISTIC_{suffix}_CV"] = stat.get("cv")
        heuristics[f"HEURISTIC_{suffix}_STATS_LIMITED"] = bool(stat.get("stats_limited", True))
    # Explicit, test-visible names used by the verdict and the profile schema.
    heuristics["HEURISTIC_H2D_COMMON_MEDIAN_BYTES_PER_S"] = stats.get("h2d_common_bytes_per_s", {}).get("median")
    heuristics["HEURISTIC_D2H_COMMON_MEDIAN_BYTES_PER_S"] = stats.get("d2h_common_bytes_per_s", {}).get("median")
    heuristics["HEURISTIC_H2D_PINNED_MEDIAN_BYTES_PER_S"] = stats.get("h2d_pinned_bytes_per_s", {}).get("median")
    heuristics["HEURISTIC_KERNEL_LAUNCH_MEDIAN_US"] = stats.get("kernel_launch_us", {}).get("median")
    max_cv = max(
        (float(s["cv"]) for s in stats.values() if s.get("cv") is not None),
        default=0.0,
    )
    heuristics["HEURISTIC_OBSERVED_MAX_CV"] = float(max_cv)
    drift_values: List[float] = []
    for key, entry in microbenchmarks.items():
        if key in ("meta", "cpu") or not isinstance(entry, dict):
            continue
        samples = entry.get("samples")
        if isinstance(samples, list):
            ratio = _drift_ratio(samples)
            if ratio is not None:
                drift_values.append(ratio)
    max_drift = max(drift_values, default=1.0)
    heuristics["HEURISTIC_OBSERVED_MAX_DRIFT_RATIO"] = (
        float(max_drift) if math.isfinite(max_drift) else None
    )

    cpu_avail, cpu_block, _ = _cpu_probe_block(microbenchmarks)
    heuristics["HEURISTIC_CPU_PROBE_AVAILABLE"] = bool(cpu_avail)
    if cpu_avail and cpu_block is not None:
        cpu_stats = _micro_stats(cpu_block)
        cpu_max_cv = max(
            (float(s["cv"]) for s in cpu_stats.values() if s.get("cv") is not None),
            default=0.0,
        )
        cpu_drifts: List[float] = []
        for key, entry in cpu_block.items():
            if key in ("meta", "available") or not isinstance(entry, dict):
                continue
            samples = entry.get("samples")
            if isinstance(samples, list):
                ratio = _drift_ratio(samples)
                if ratio is not None:
                    cpu_drifts.append(ratio)
        heuristics["HEURISTIC_CPU_OBSERVED_MAX_CV"] = float(cpu_max_cv)
        cpu_max_drift = max(cpu_drifts, default=1.0)
        heuristics["HEURISTIC_CPU_OBSERVED_MAX_DRIFT_RATIO"] = (
            float(cpu_max_drift) if math.isfinite(cpu_max_drift) else None
        )

    heuristics["HEURISTIC_WARN_CV"] = HEURISTIC_WARN_CV
    heuristics["HEURISTIC_WARN_DRIFT_RATIO"] = HEURISTIC_WARN_DRIFT_RATIO
    heuristics["HEURISTIC_WARN_P95_MEDIAN_RATIO"] = HEURISTIC_WARN_P95_MEDIAN_RATIO
    heuristics["HEURISTIC_WARN_MEDIAN_P05_RATIO"] = HEURISTIC_WARN_MEDIAN_P05_RATIO
    heuristics["HEURISTIC_WARN_MAD_MEDIAN_RATIO"] = HEURISTIC_WARN_MAD_MEDIAN_RATIO
    heuristics["HEURISTIC_MIN_SAMPLES"] = HEURISTIC_MIN_SAMPLES
    heuristics["HEURISTIC_METRIC_POLARITY"] = dict(HEURISTIC_METRIC_POLARITY)
    heuristics["HEURISTIC_NOTE"] = "Non-causal classification thresholds; no causal claim is made."
    return heuristics


def _check_block_quality(
    label_prefix: str,
    block: Dict[str, Any],
    stats: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Check CV, bidirectional drift, and bidirectional tail/MAD dispersion (non-causal)."""
    quality: List[str] = []
    for key, stat in stats.items():
        label = f"{label_prefix}{key}"
        cv = stat.get("cv")
        if cv is not None and float(cv) > HEURISTIC_WARN_CV:
            quality.append(
                f"WARN: {label} cv={float(cv):.3f} exceeds "
                f"HEURISTIC_WARN_CV={HEURISTIC_WARN_CV}; statistics only, no cause inferred"
            )
        entry = block.get(key)
        if isinstance(entry, dict) and isinstance(entry.get("samples"), list):
            ratio = _drift_ratio(entry["samples"])
            if ratio is not None and ratio > HEURISTIC_WARN_DRIFT_RATIO:
                direction = _drift_direction(entry["samples"]) or "changed"
                ratio_txt = "inf" if math.isinf(ratio) else f"{ratio:.3f}"
                quality.append(
                    f"WARN: {label} observed drift ratio={ratio_txt} ({direction}) exceeds "
                    f"HEURISTIC_WARN_DRIFT_RATIO={HEURISTIC_WARN_DRIFT_RATIO}; no cause inferred"
                )
        median = stat.get("median")
        p95 = stat.get("p95")
        p05 = stat.get("p05")
        if median is not None and p95 is not None:
            if median > 0 and (p95 / median) > HEURISTIC_WARN_P95_MEDIAN_RATIO:
                quality.append(
                    f"WARN: {label} p95/median={p95 / median:.3f} exceeds "
                    f"HEURISTIC_WARN_P95_MEDIAN_RATIO={HEURISTIC_WARN_P95_MEDIAN_RATIO}; no cause inferred"
                )
            elif median <= 0 and p95 > 0:
                quality.append(
                    f"WARN: {label} p95/median=inf exceeds "
                    f"HEURISTIC_WARN_P95_MEDIAN_RATIO={HEURISTIC_WARN_P95_MEDIAN_RATIO}; no cause inferred"
                )
        if median is not None and median > 0 and p05 is not None:
            if p05 > 0 and (median / p05) > HEURISTIC_WARN_MEDIAN_P05_RATIO:
                quality.append(
                    f"WARN: {label} median/p05={median / p05:.3f} exceeds "
                    f"HEURISTIC_WARN_MEDIAN_P05_RATIO={HEURISTIC_WARN_MEDIAN_P05_RATIO}; no cause inferred"
                )
            elif p05 <= 0:
                quality.append(
                    f"WARN: {label} median/p05=inf exceeds "
                    f"HEURISTIC_WARN_MEDIAN_P05_RATIO={HEURISTIC_WARN_MEDIAN_P05_RATIO}; no cause inferred"
                )
        if median and stat.get("mad") is not None and median > 0:
            mad_ratio = stat["mad"] / median
            if mad_ratio > HEURISTIC_WARN_MAD_MEDIAN_RATIO:
                quality.append(
                    f"WARN: {label} MAD/median={mad_ratio:.3f} exceeds "
                    f"HEURISTIC_WARN_MAD_MEDIAN_RATIO={HEURISTIC_WARN_MAD_MEDIAN_RATIO}; no cause inferred"
                )
    return quality


def evaluate_profile(
    inventory: Dict[str, Any],
    microbenchmarks: Dict[str, Any],
) -> Tuple[Dict[str, Any], str, List[str]]:
    """Return (heuristics, raw_verdict, reasons).

    NO-GO is reserved for hard failures; quality/noise/throttling/drift produce
    WARN. Overrides are applied by ``build_profile`` and recorded there.
    """
    stats = _micro_stats(microbenchmarks)
    heuristics = _named_heuristics(stats, microbenchmarks)
    reasons = _hard_failures(inventory, microbenchmarks)
    if reasons:
        return heuristics, "NO-GO", reasons

    quality = _check_block_quality("", microbenchmarks, stats)
    cpu_avail, cpu_block, _ = _cpu_probe_block(microbenchmarks)
    if cpu_avail and cpu_block is not None:
        cpu_stats = _micro_stats(cpu_block)
        quality.extend(_check_block_quality("cpu.", cpu_block, cpu_stats))
    if quality:
        return heuristics, "WARN", quality
    return heuristics, "GO", []


def _verdict_block(raw: str, allow_warn: bool, strict: bool, reasons: Sequence[str]) -> Dict[str, Any]:
    effective = raw
    applied = False
    action = "none"
    if raw == "WARN" and allow_warn and not strict:
        effective = "GO"
        applied = True
        action = "allow-warn: WARN promoted to GO"
    elif raw == "WARN" and strict:
        effective = "NO-GO"
        applied = True
        action = "strict: WARN demoted to NO-GO"
    return {
        "raw_verdict": raw,
        "effective_verdict": effective,
        "reasons": list(reasons),
        "override": {
            "allow_warn": bool(allow_warn),
            "strict": bool(strict),
            "applied": applied,
            "action": action,
        },
    }


def diff_profiles(previous: Optional[Dict[str, Any]], current: Dict[str, Any]) -> Dict[str, Any]:
    """Compare inventory/facts for relative-comparison compatibility."""
    if previous is None:
        return {
            "previous_profile": None,
            "compatible_for_relative_compare": None,
            "notes": ["No previous profile available; relative comparison not assessed."],
        }
    notes: List[str] = []
    prev_inv = previous.get("inventory") or {}
    curr_inv = current.get("inventory") or {}
    prev_gpu = prev_inv.get("gpu") or {}
    curr_gpu = curr_inv.get("gpu") or {}
    prev_names = sorted(str(d.get("name", "")) for d in (prev_gpu.get("devices") or []) if isinstance(d, dict))
    curr_names = sorted(str(d.get("name", "")) for d in (curr_gpu.get("devices") or []) if isinstance(d, dict))
    if prev_gpu.get("count") != curr_gpu.get("count") or prev_names != curr_names:
        notes.append("GPU device name/count differs from previous profile.")

    def _stack(inv: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for p in (inv.get("opencl") or {}).get("platforms", []) or []:
            if isinstance(p, dict):
                out.append(str(p.get("name", "")))
                out.append(str(p.get("version", "")))
        return sorted(out)

    if _stack(prev_inv) != _stack(curr_inv):
        notes.append("OpenCL ICD/platform stack differs from previous profile.")
    prev_micro = previous.get("microbenchmarks") or {}
    curr_micro = current.get("microbenchmarks") or {}
    prev_mdev = (prev_micro.get("meta") or {}).get("device_type")
    curr_mdev = (curr_micro.get("meta") or {}).get("device_type")
    if prev_mdev and curr_mdev and str(prev_mdev).upper() != str(curr_mdev).upper():
        notes.append(f"Microbenchmark device type differs from previous profile ({prev_mdev} vs {curr_mdev}).")
    def _drivers(gpu: Dict[str, Any]) -> Any:
        if "driver_version" in gpu and gpu.get("driver_version") is not None:
            return str(gpu.get("driver_version"))
        return sorted(str(d.get("driver_version", "")) for d in (gpu.get("devices") or []) if isinstance(d, dict))

    if _drivers(prev_gpu) != _drivers(curr_gpu):
        notes.append("GPU driver version differs from previous profile.")

    def _mpi_version(inv: Dict[str, Any]) -> Any:
        mpi = inv.get("mpi") or {}
        if "version" in mpi and mpi.get("version") is not None:
            return str(mpi.get("version"))
        return (str(mpi.get("mpicc_version", "")), str(mpi.get("mpirun_version", "")))

    if _mpi_version(prev_inv) != _mpi_version(curr_inv):
        notes.append("MPI version differs from previous profile.")
    prev_verdict = (previous.get("verdict") or {}).get("effective_verdict")
    curr_verdict = (current.get("verdict") or {}).get("effective_verdict")
    if prev_verdict != curr_verdict:
        notes.append("Effective verdict differs from previous profile.")
    compatible = not notes
    if compatible:
        notes.append("Inventory and OpenCL stack match previous profile; relative comparison is compatible.")
    return {
        "previous_profile": str(previous.get("output_path") or previous.get("generated_at") or "unknown"),
        "compatible_for_relative_compare": compatible,
        "notes": notes,
    }


def build_profile(
    *,
    inventory: Dict[str, Any],
    microbenchmarks: Dict[str, Any],
    allow_warn: bool = False,
    strict: bool = False,
    previous_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble a complete session profile from inventory and microbenchmarks."""
    heuristics, raw, reasons = evaluate_profile(inventory, microbenchmarks)
    stats = _micro_stats(microbenchmarks)
    micro_with_stats: Dict[str, Any] = {}
    for key, entry in microbenchmarks.items():
        if key == "cpu" and isinstance(entry, dict):
            cpu_avail, cpu_block, cpu_reason = _cpu_probe_block(microbenchmarks)
            if cpu_avail and cpu_block is not None:
                cpu_stats = _micro_stats(cpu_block)
                cpu_merged: Dict[str, Any] = {}
                for ck, ce in cpu_block.items():
                    if isinstance(ce, dict) and ck in cpu_stats:
                        cm = dict(ce)
                        cm["stats"] = cpu_stats[ck]
                        cpu_merged[ck] = cm
                    else:
                        cpu_merged[ck] = ce
                cpu_merged["available"] = True
                micro_with_stats["cpu"] = cpu_merged
            elif cpu_avail and entry.get("primary") is True:
                micro_with_stats["cpu"] = dict(entry)
            else:
                micro_with_stats["cpu"] = {"available": False, "reason": cpu_reason}
        elif isinstance(entry, dict) and key in stats:
            merged = dict(entry)
            merged["stats"] = stats[key]
            micro_with_stats[key] = merged
        else:
            micro_with_stats[key] = entry
    if "cpu" not in micro_with_stats:
        micro_with_stats["cpu"] = {"available": False, "reason": "no OpenCL CPU probe data present"}
    profile: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inventory": dict(inventory),
        "microbenchmarks": micro_with_stats,
        "heuristics": heuristics,
        "stats_limited_any": any(bool(s.get("stats_limited", True)) for s in stats.values()),
        "verdict": _verdict_block(raw, allow_warn, strict, reasons),
        "diff_against_previous": None,
    }
    profile["diff_against_previous"] = diff_profiles(previous_profile, profile)
    return profile


def _safe_text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _safe_command(
    cmd: str,
    args: Sequence[str],
    env: Optional[Dict[str, str]] = None,
    timeout_s: Optional[float] = None,
) -> str:
    """Run a probe command with a bounded timeout; return combined output."""
    environ = env if env is not None else os.environ
    timeout = timeout_s if timeout_s is not None else float(environ.get(PROBE_TIMEOUT_S_ENV, "10") or 10)
    try:
        proc = subprocess.run(
            [cmd, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        return (proc.stdout or "") + (proc.stderr or "")
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
        return f"__PROBE_ERROR__: {exc}"


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def detect_mps(environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Record MPS environment hints only. Never starts or enables MPS."""
    env = environ if environ is not None else os.environ
    hints = [k for k in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_SERVER_DIRECTORY") if env.get(k)]
    return {
        "detected": bool(hints),
        "enabled": False,
        "hints": hints,
        "note": "Detected/recorded only. MPS is never enabled or required by this audit.",
    }


def collect_inventory(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Collect session inventory using injectable CLI probes.

    Environment overrides: HARMONY_NVIDIA_SMI, HARMONY_CLINFO, HARMONY_MPICC,
    HARMONY_MPIRUN, HARMONY_SESSION_AUDIT_PROBE_TIMEOUT_S.
    """
    environ = env if env is not None else os.environ
    nvidia_smi = environ.get(NVIDIA_SMI_ENV, "nvidia-smi")
    clinfo = environ.get(CLINFO_ENV, "clinfo")
    mpicc = environ.get(MPICC_ENV, "mpicc")
    mpirun = environ.get(MPIRUN_ENV, "mpirun")

    smi_out = _safe_command(
        nvidia_smi,
        ["--query-gpu=name,driver_version,memory.total,compute_cap",
         "--format=csv,noheader,nounits"],
        env=dict(environ),
    )
    smi_error = smi_out.startswith("__PROBE_ERROR__")
    cuda_version: Optional[str] = None
    if not smi_error:
        banner = _safe_command(nvidia_smi, [], env=dict(environ))
        if not banner.startswith("__PROBE_ERROR__"):
            match = re.search(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)*)", banner)
            if match:
                cuda_version = match.group(1)
    gpu_lines = [line.strip() for line in smi_out.splitlines() if line.strip() and not line.startswith("__PROBE_ERROR__")]
    devices: List[Dict[str, Any]] = []
    for line in gpu_lines:
        fields = [f.strip() for f in line.split(",")]
        devices.append({
            "name": fields[0] if fields else "unknown",
            "driver_version": fields[1] if len(fields) > 1 else None,
            "memory_mib": float(fields[2]) if len(fields) > 2 and fields[2].replace(".", "", 1).isdigit() else None,
            "cuda_version": cuda_version,
            "compute_cap": fields[3] if len(fields) > 3 else None,
        })

    clinfo_short = _safe_command(clinfo, ["-l"])
    clinfo_full = _safe_command(clinfo, [])
    clinfo_error = clinfo_short.startswith("__PROBE_ERROR__")
    platforms: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    def _clinfo_value(raw_line: str, label: str) -> str:
        after = raw_line[len(label):].strip()
        if after.startswith(":"):
            after = after[1:].strip()
        return after

    for raw in clinfo_full.splitlines():
        line = raw.strip()
        low = line.lower()
        if low.startswith("platform name"):
            pname = _clinfo_value(line, "platform name")
            current = {"name": pname, "version": None, "devices": []}
            platforms.append(current)
        elif current is not None and low.startswith("platform version") and not current.get("version"):
            current["version"] = _clinfo_value(line, "platform version")
        elif low.startswith("device name") and current is not None:
            dname = _clinfo_value(line, "device name")
            if current["devices"] and current["devices"][-1].get("name") in ("unknown", ""):
                current["devices"][-1]["name"] = dname
            else:
                current["devices"].append({"name": dname, "type": "UNKNOWN"})
        elif low.startswith("device type") and current is not None:
            dtype = "GPU" if "GPU" in line.upper() else ("CPU" if "CPU" in line.upper() else "UNKNOWN")
            if current["devices"] and current["devices"][-1].get("type") == "UNKNOWN":
                current["devices"][-1]["type"] = dtype
            elif not current["devices"] or current["devices"][-1].get("type") != "UNKNOWN":
                current["devices"].append({"name": "unknown", "type": dtype})
    # clinfo prints a header summary line before the detailed section; drop empty
    # duplicate platform entries when a detailed entry with the same name exists.
    names_with_devices = {p["name"] for p in platforms if p.get("devices")}
    platforms = [p for p in platforms if p.get("devices") or p["name"] not in names_with_devices]
    if not platforms and not clinfo_error:
        curr_p: Optional[Dict[str, Any]] = None
        for raw in clinfo_short.splitlines():
            line = raw.strip()
            if line.startswith("Platform #"):
                pname = line.split(":", 1)[-1].strip() if ":" in line else line
                curr_p = {"name": pname, "version": None, "devices": []}
                platforms.append(curr_p)
            elif "Device #" in line and curr_p is not None:
                dname = line.split(":", 1)[-1].strip() if ":" in line else line
                d_type = "UNKNOWN"
                if re.search(r"\b(cpu|pthread|pocl)\b", dname, re.I) or re.search(r"\b(cpu|pocl)\b", curr_p["name"], re.I):
                    d_type = "CPU"
                elif re.search(r"\b(gpu|nvidia|cuda|geforce|tesla|quadro|rtx|radeon)\b", dname, re.I) or re.search(r"\b(nvidia|cuda|amd)\b", curr_p["name"], re.I):
                    d_type = "GPU"
                curr_p["devices"].append({"name": dname, "type": d_type})
        if not platforms and "platform" in clinfo_short.lower():
            # Preserve a minimal record when clinfo -l succeeds but full details are sparse.
            platforms.append({"name": "detected", "version": None, "devices": []})

    all_opencl_devices: List[Dict[str, Any]] = []
    opencl_gpu_devices: List[Dict[str, Any]] = []
    opencl_cpu_devices: List[Dict[str, Any]] = []
    for p in platforms:
        pname = p.get("name")
        pver = p.get("version")
        for d in p.get("devices") or []:
            d_entry = {
                "name": d.get("name"),
                "type": d.get("type"),
                "platform": pname,
                "platform_version": pver,
            }
            all_opencl_devices.append(d_entry)
            dtype_up = str(d.get("type", "")).upper()
            if dtype_up == "GPU":
                opencl_gpu_devices.append(d_entry)
            elif dtype_up == "CPU":
                opencl_cpu_devices.append(d_entry)

    mpicc_out = _safe_command(mpicc, ["--version"])
    mpirun_out = _safe_command(mpirun, ["--version"])
    mpi_available = not mpicc_out.startswith("__PROBE_ERROR__") and not mpirun_out.startswith("__PROBE_ERROR__")

    cpu_model = None
    for line in _read_text("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            cpu_model = line.split(":", 1)[-1].strip()
            break
    affinity: Optional[int] = None
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # pragma: no cover - platform-specific
        affinity = os.cpu_count()
    governor = None
    for path in ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",):
        governor = _read_text(path).strip() or None
    mem_total = mem_available = None
    for line in _read_text("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            mem_total = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            mem_available = int(line.split()[1])

    cgroup: Dict[str, Any] = {}
    for key, path in (
        ("cpu_max", "/sys/fs/cgroup/cpu.max"),
        ("memory_max", "/sys/fs/cgroup/memory.max"),
    ):
        value = _read_text(path).strip()
        if value:
            cgroup[key] = value

    hypervisor = None
    detect_virt = _safe_command("systemd-detect-virt", [])
    if not detect_virt.startswith("__PROBE_ERROR__") and detect_virt.strip():
        hypervisor = detect_virt.strip()

    storage_path = environ.get("HARMONY_AUDIT_STORAGE_PATH", "/tmp")
    fstype = None
    mount_source = None
    mounts = _read_text("/proc/mounts").splitlines()
    for line in mounts:
        parts = line.split()
        if len(parts) >= 3 and parts[1] == storage_path:
            mount_source, fstype = parts[0], parts[2]
            break

    python_version = sys.version.split()[0]
    return {
        "gpu": {
            "count": len(devices),
            "devices": devices,
            "probe_error": smi_error,
        },
        "cpu": {
            "model": cpu_model,
            "logical_cores": os.cpu_count(),
            "affinity_count": affinity,
            "governor": governor,
        },
        "memory": {"mem_total_kib": mem_total, "mem_available_kib": mem_available},
        "cgroup": cgroup,
        "virtualization": {
            "hypervisor": hypervisor,
            "systemd_detect_virt": None if detect_virt.startswith("__PROBE_ERROR__") else detect_virt.strip() or None,
        },
        "mpi": {
            "available": mpi_available,
            "mpicc_version": mpicc_out.strip() or None,
            "mpirun_version": mpirun_out.strip() or None,
        },
        "opencl": {
            "available": not clinfo_error,
            "platforms": platforms,
            "devices": all_opencl_devices,
            "gpu_devices": opencl_gpu_devices,
            "cpu_devices": opencl_cpu_devices,
            "clinfo_summary": clinfo_short.strip() or None,
        },
        "mps": detect_mps(environ),
        "storage": {
            "path": storage_path,
            "fstype": fstype,
            "mount_source": mount_source,
        },
        "tooling": {
            "python": bool(python_version),
            "python_version": python_version,
            "clinfo": not clinfo_error,
            "nvidia_smi": not smi_error,
        },
    }


def _compile_and_run_builtin_opencl_probe(
    environ: Dict[str, str],
    device_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Compile and execute ``colab/opencl_microbench.c`` on-the-fly with OpenCL.

    Uses the same C compiler / OpenCL ICD stack as the HARMONY workloads.
    Returns a dict with ``meta.fatal_error`` if the helper, compiler, or OpenCL
    headers/libraries are unavailable.
    """
    src = COLAB_DIR / "opencl_microbench.c"
    if not src.is_file():
        return {
            "meta": {
                "warmup": 0,
                "repetitions": 0,
                "opencl_stack": None,
                "probe": None,
                "fatal_error": "No OpenCL microbenchmark probe configured "
                               f"(set {OPENCL_PROBE_ENV} or pass --microbench-json; "
                               f"missing builtin helper {src}).",
            }
        }
    cc = environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        return {
            "meta": {
                "warmup": 0,
                "repetitions": 0,
                "opencl_stack": None,
                "probe": str(src),
                "fatal_error": "No C compiler found to build builtin OpenCL microbenchmark helper "
                               f"(set {OPENCL_PROBE_ENV} or pass --microbench-json).",
            }
        }
    timeout = float(environ.get(PROBE_TIMEOUT_S_ENV, "60") or 60)
    with tempfile.TemporaryDirectory(prefix="harmony_ocl_bench_") as tmpdir:
        binary = Path(tmpdir) / "opencl_microbench"
        compile_cmd = [
            cc, "-O2", "-std=c11", "-DCL_TARGET_OPENCL_VERSION=120",
            str(src), "-o", str(binary), "-lOpenCL",
        ]
        try:
            comp = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=dict(environ),
                check=False,
            )
        except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
            return {
                "meta": {
                    "warmup": 0,
                    "repetitions": 0,
                    "probe": str(src),
                    "fatal_error": f"Failed to invoke C compiler for OpenCL helper: {exc}",
                }
            }
        if comp.returncode != 0:
            detail = (comp.stderr or comp.stdout or "").strip().splitlines()
            summary = detail[-1] if detail else f"exit {comp.returncode}"
            return {
                "meta": {
                    "warmup": 0,
                    "repetitions": 0,
                    "probe": str(src),
                    "fatal_error": f"Failed to compile OpenCL helper ({summary}); "
                                   f"install OpenCL headers/ICD or set {OPENCL_PROBE_ENV}.",
                }
            }
        storage_path = environ.get("HARMONY_AUDIT_STORAGE_PATH", "/tmp")
        target_dtype = device_type or environ.get(OPENCL_DEVICE_TYPE_ENV)
        bench_args = ["--fs-dir", storage_path]
        if target_dtype:
            bench_args.extend(["--device-type", target_dtype.lower()])
        output = _safe_command(
            str(binary),
            bench_args,
            env=dict(environ),
            timeout_s=timeout,
        )
    if output.startswith("__PROBE_ERROR__"):
        return {"meta": {"warmup": 0, "repetitions": 0, "probe": str(src), "fatal_error": output}}
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        return {"meta": {"warmup": 0, "repetitions": 0, "probe": str(src), "fatal_error": f"Invalid builtin probe JSON: {exc}"}}
    if not isinstance(data, dict):
        return {"meta": {"warmup": 0, "repetitions": 0, "probe": str(src), "fatal_error": "Builtin probe JSON must be an object"}}
    data.setdefault("meta", {})
    return data


def run_opencl_microbenchmark_probe(
    env: Optional[Dict[str, str]] = None,
    device_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Run an OpenCL-only microbenchmark probe and parse its JSON.

    Uses ``HARMONY_OPENCL_PROBE`` when set; otherwise compiles and runs the
    built-in ``colab/opencl_microbench.c`` helper against the local OpenCL ICD.
    If neither succeeds, returns an explicit ``meta.fatal_error`` so the
    verdict is NO-GO rather than a silently fabricated measurement.
    """
    environ = env if env is not None else os.environ
    target_dtype = device_type or environ.get(OPENCL_DEVICE_TYPE_ENV)
    probe = environ.get(OPENCL_PROBE_ENV)
    if not probe:
        return _compile_and_run_builtin_opencl_probe(environ, device_type=target_dtype)
    probe_args = ["--device-type", target_dtype.lower()] if target_dtype else []
    output = _safe_command(probe, probe_args, env=dict(environ))
    if output.startswith("__PROBE_ERROR__"):
        return {"meta": {"warmup": 0, "repetitions": 0, "fatal_error": output}}
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        return {"meta": {"warmup": 0, "repetitions": 0, "fatal_error": f"Invalid probe JSON: {exc}"}}
    if not isinstance(data, dict):
        return {"meta": {"warmup": 0, "repetitions": 0, "fatal_error": "Probe JSON must be an object"}}
    data.setdefault("meta", {})
    return data


def _load_json(path: str) -> Dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def run_audit(
    *,
    inventory_json: Optional[str] = None,
    microbench_json: Optional[str] = None,
    previous_json: Optional[str] = None,
    output: Optional[str] = None,
    allow_warn: bool = False,
    strict: bool = False,
    device_type: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run the audit and write ``session_profile.json``; return the profile."""
    environ = env if env is not None else os.environ
    inventory = _load_json(inventory_json) if inventory_json else collect_inventory(environ)
    micro = _load_json(microbench_json) if microbench_json else run_opencl_microbenchmark_probe(environ, device_type=device_type)
    previous: Optional[Dict[str, Any]] = None
    out_path = Path(output) if output else Path.cwd() / PROFILE_NAME
    if previous_json:
        previous = _load_json(previous_json)
    elif out_path.parent.joinpath(PREVIOUS_PROFILE_NAME).is_file():
        previous = _load_json(str(out_path.parent / PREVIOUS_PROFILE_NAME))

    profile = build_profile(
        inventory=inventory,
        microbenchmarks=micro,
        allow_warn=allow_warn,
        strict=strict,
        previous_profile=previous,
    )
    profile["output_path"] = str(out_path.resolve())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(profile, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return profile


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HARMONY Colab session audit gate (OpenCL-only, no PyTorch/CUDA runtime).",
    )
    parser.add_argument("--output", default=None, help=f"Profile output path (default: ./{PROFILE_NAME})")
    parser.add_argument("--inventory-json", default=None, help="Fixture/injected inventory JSON (skips hardware probes)")
    parser.add_argument("--microbench-json", default=None, help="Fixture/injected OpenCL microbenchmark JSON")
    parser.add_argument("--previous-profile", default=None, help="Previous session_profile.json for diffing")
    parser.add_argument("--allow-warn", action="store_true", help="Apply WARN override: effective verdict GO")
    parser.add_argument("--strict", action="store_true", help="Apply strict override: effective verdict NO-GO for WARN")
    parser.add_argument("--device-type", default=None, choices=["gpu", "cpu", "all"], help="OpenCL device type to probe (default: all)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    profile = run_audit(
        inventory_json=args.inventory_json,
        microbench_json=args.microbench_json,
        previous_json=args.previous_profile,
        output=args.output,
        allow_warn=args.allow_warn,
        strict=args.strict,
        device_type=args.device_type,
    )
    verdict = profile["verdict"]
    print(
        f"session audit: raw={verdict['raw_verdict']} "
        f"effective={verdict['effective_verdict']} "
        f"profile={profile['output_path']}"
    )
    for reason in verdict["reasons"]:
        print(f"  - {reason}")
    if verdict["override"]["applied"]:
        print(f"  - override: {verdict['override']['action']}")
    return 0 if verdict["effective_verdict"] == "GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
