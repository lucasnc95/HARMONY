"""Pure-stdlib parsing and summary helpers for Colab Pre-Cluster Validation artifacts.

Designed for offline deterministic testing (no GPU or matplotlib dependency) and
imported by interactive visualization cells in colab/harmony_colab.ipynb.
"""

import argparse
import contextlib
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import analyze_super_matrix as _asm  # noqa: E402

ADR_0002_BOUNDARY_NOTE = (
    "ADR-0002 Operational Boundary: Pre-Cluster Validation executes on a single-node "
    "virtualized Colab GPU with oversubscribed MPI ranks. Visualizations inspect "
    "functional correctness, hardware probing, and snapshot integrity only; they "
    "cannot substitute multi-node PBS cluster evaluations or support cluster "
    "scalability or speedup claims."
)

BOUNDARY_NOTE = (
    "Pre-Cluster Validation runs on a single-node virtualized Colab GPU with "
    "oversubscribed MPI ranks (shared L4, no MIG isolation). Results validate "
    "functional correctness, stability, and relative behavior only; they cannot "
    "substitute multi-node PBS cluster evaluations or support cluster "
    "scalability/speedup claims. Mode A modeled projections are conditional "
    "sensitivity, not absolute cluster prediction."
)

FEEDBACK_BIAS_NOTE = (
    "In Mode A, adaptive/dynamic_threshold made migration decisions reacting to "
    "real loopback/L4 contention, not to the simulated network profile. Network "
    "projections are conditional sensitivity given observed decisions, not "
    "counterfactual balancer behavior. No unmeasured causal attribution."
)

PHASE3_BENCHMARKS = ("kneighbor", "leanmd")
PHASE3_ALGOS = ("erad", "hwtopolb")


def find_latest_runs_dir(runs_root: Any) -> Optional[Path]:
    """Return the latest colab_* directory under runs_root, or None if absent."""
    if not runs_root:
        return None
    root = Path(runs_root)
    if not root.is_dir():
        return None
    candidates = sorted(
        p for p in root.iterdir()
        if p.is_dir() and p.name.startswith("colab_")
    )
    return candidates[-1] if candidates else None


def _compute_imbalance_ratio(values: List[float]) -> Optional[float]:
    """Return max / mean for positive load values, or None when undefined."""
    if len(values) < 2:
        return None
    mean_val = statistics.mean(values)
    if mean_val <= 0.0:
        return None
    return max(values) / mean_val


def _summarize_single_benchmark_run(
    csv_path: Path,
    report_path: Path,
) -> Optional[Dict[str, Any]]:
    """Parse per-iteration CSV and companion *_report.csv for one benchmark/algo."""
    csv_data = _asm.parse_csv_file(csv_path) if csv_path.is_file() else None
    report_data = _asm.parse_timing_report_csv(report_path) if report_path.is_file() else None
    if csv_data is None and report_data is None:
        return None

    steps = csv_data["steps"] if csv_data else []
    iterations = [s["iteration"] for s in steps]
    step_times = [s["step_time_s"] for s in steps]
    rebalance_iters = [s["iteration"] for s in steps if s.get("rebalanced")]

    devices = report_data.get("devices", []) if report_data else []
    run_meta = (report_data.get("run") or {}) if report_data else {}
    balance_events = report_data.get("balance", []) if report_data else []

    elements = [float(d.get("elements", 0)) for d in devices]
    compute_times = [float(d.get("compute_s", 0.0)) for d in devices]

    rebalance_count = (
        csv_data["rebalance_count"]
        if csv_data is not None
        else int(run_meta.get("balance_applied", 0))
    )
    bytes_moved = int(run_meta.get("bytes_moved", 0))
    if bytes_moved == 0 and balance_events:
        bytes_moved = sum(int(b.get("bytes_moved", 0)) for b in balance_events if b.get("applied"))

    return {
        "csv_path": str(csv_path) if csv_path.is_file() else None,
        "report_csv_path": str(report_path) if report_path.is_file() else None,
        "step_count": len(steps) if steps else int(run_meta.get("iterations", 0)),
        "iterations": iterations,
        "step_times_s": step_times,
        "total_step_time_s": sum(step_times) if step_times else float(run_meta.get("wall_s", 0.0)),
        "mean_step_time_s": statistics.mean(step_times) if step_times else 0.0,
        "median_step_time_s": statistics.median(step_times) if step_times else 0.0,
        "min_step_time_s": min(step_times) if step_times else 0.0,
        "max_step_time_s": max(step_times) if step_times else 0.0,
        "rebalance_count": rebalance_count,
        "rebalance_iterations": rebalance_iters,
        "avg_rebalance_gain_s": csv_data["avg_rebalance_gain"] if csv_data else 0.0,
        "execution_modes": sorted(csv_data["execution_modes"]) if csv_data else [],
        "wall_s": run_meta.get("wall_s"),
        "bytes_moved": bytes_moved,
        "devices": devices,
        "element_imbalance_ratio": _compute_imbalance_ratio(elements),
        "compute_imbalance_ratio": _compute_imbalance_ratio(compute_times),
        "balance_events": balance_events,
    }


def _run_super_job_summarize_only(runs_path: Path, expected_iterations: int) -> List[Dict[str, str]]:
    """Invoke Super Job analyzer in read-only mode using a temporary output directory."""
    runs = _asm.discover_runs(runs_path, expected_iterations=max(1, expected_iterations))
    if not runs:
        return []
    with tempfile.TemporaryDirectory(prefix="harmony_viz_summary_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            _asm.generate_artifacts(tmp_path, runs, telemetry_records=[])
        summary_csv = tmp_path / "super_matrix_summary.csv"
        if not summary_csv.is_file():
            return []
        with open(summary_csv, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


def summarize_phase3_benchmarks(
    runs_dir: Any,
    use_super_job_analyzer: bool = False,
) -> Dict[str, Any]:
    """Summarize Phase 3 benchmark CSVs (erad vs. hwtopolb) in runs_dir."""
    if not runs_dir:
        return {"present": False, "benchmarks": {}}
    runs_path = Path(runs_dir)
    if not runs_path.is_dir():
        return {"present": False, "benchmarks": {}}

    benchmarks: Dict[str, Any] = {}
    max_steps = 0

    for bench in PHASE3_BENCHMARKS:
        algos: Dict[str, Any] = {}
        for algo in PHASE3_ALGOS:
            csv_path = runs_path / f"{bench}_{algo}.csv"
            report_path = runs_path / f"{bench}_{algo}_report.csv"
            parsed = _summarize_single_benchmark_run(csv_path, report_path)
            if parsed is not None:
                algos[algo] = parsed
                max_steps = max(max_steps, parsed["step_count"])
        if algos:
            benchmarks[bench] = {
                "algorithms": algos,
                "erad_vs_hwtopolb": _build_algo_comparison(algos),
            }

    result: Dict[str, Any] = {
        "present": bool(benchmarks),
        "runs_dir": str(runs_path),
        "benchmarks": benchmarks,
    }
    if use_super_job_analyzer and benchmarks:
        result["super_job_summary"] = _run_super_job_summarize_only(runs_path, max_steps or 20)
    return result


def _build_algo_comparison(algos: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Build descriptive comparison fields between erad and hwtopolb."""
    erad = algos.get("erad")
    hw = algos.get("hwtopolb")
    if not erad or not hw:
        return {}
    return {
        "erad_mean_step_time_s": erad["mean_step_time_s"],
        "hwtopolb_mean_step_time_s": hw["mean_step_time_s"],
        "erad_rebalance_count": erad["rebalance_count"],
        "hwtopolb_rebalance_count": hw["rebalance_count"],
        "erad_element_imbalance_ratio": erad["element_imbalance_ratio"],
        "hwtopolb_element_imbalance_ratio": hw["element_imbalance_ratio"],
    }


_BENIGN_THROTTLE_TOKENS = {
    "",
    "none",
    "gpuidle",
    "gpu_idle",
    "gpu idle",
    "not active",
    "not supported",
    "[not supported]",
    "[n/a]",
    "n/a",
}


NVML_THROTTLE_REASON_GPU_IDLE_MASK = 0x1


def _classify_throttle_reasons(throttle_raw: str) -> List[str]:
    """Extract active non-idle throttling reasons from clocks_throttle_reasons.active."""
    active: List[str] = []
    seen = set()
    for token in re.split(r"[,|]+", throttle_raw or ""):
        tok = token.strip()
        if not tok:
            continue
        if re.match(r"^0x[0-9a-fA-F]+$", tok):
            if (int(tok, 16) & ~NVML_THROTTLE_REASON_GPU_IDLE_MASK) != 0 and tok not in seen:
                seen.add(tok)
                active.append(tok)
        elif tok.lower() not in _BENIGN_THROTTLE_TOKENS and tok not in seen:
            seen.add(tok)
            active.append(tok)
    return active


def _metric_range(values: List[Any]) -> Optional[Tuple[Any, Any]]:
    """Return (min, max) for non-empty metric series, or None."""
    return (min(values), max(values)) if values else None


def summarize_telemetry(telemetry_path: Any) -> Dict[str, Any]:
    """Parse hardware_telemetry.log and highlight clocks_throttle_reasons.active events."""
    empty_result: Dict[str, Any] = {
        "present": False,
        "sample_count": 0,
        "unavailable_count": 0,
        "throttling_detected": False,
        "throttled_sample_count": 0,
        "throttled_indices": [],
        "active_throttle_reasons": [],
        "temperature_range_c": None,
        "utilization_range_pct": None,
        "graphics_clock_range_mhz": None,
        "memory_clock_range_mhz": None,
        "power_draw_range_w": None,
        "samples": [],
    }
    if not telemetry_path:
        return empty_result
    path = Path(telemetry_path)
    if not path.is_file():
        return empty_result

    raw_records = _asm.parse_hardware_telemetry(path)
    samples: List[Dict[str, Any]] = []
    unavailable_count = 0
    throttled_indices: List[int] = []
    active_reasons: List[str] = []
    seen_reasons = set()

    for rec in raw_records:
        name = (rec.get("name") or "").strip()
        throttle_raw = (rec.get("throttle_reasons") or "").strip()
        if not rec.get("available", True) or name.lower() == "placeholder" or throttle_raw.startswith("[N/A]"):
            unavailable_count += 1
            continue

        sample_reasons = _classify_throttle_reasons(throttle_raw)
        is_throttled = len(sample_reasons) > 0
        idx = len(samples)
        if is_throttled:
            throttled_indices.append(idx)
            for reason in sample_reasons:
                if reason not in seen_reasons:
                    seen_reasons.add(reason)
                    active_reasons.append(reason)

        samples.append({
            "index": idx,
            "host": rec.get("host"),
            "rank": rec.get("rank"),
            "timestamp": rec.get("timestamp", ""),
            "name": name,
            "temperature_gpu": rec.get("temperature_gpu", 0),
            "utilization_gpu_pct": rec.get("utilization_gpu_pct", 0),
            "clocks_graphics_mhz": rec.get("clocks_graphics_mhz", 0),
            "clocks_memory_mhz": rec.get("clocks_memory_mhz", 0),
            "power_draw_w": rec.get("power_draw_w", 0.0),
            "clocks_throttle_reasons_active": throttle_raw,
            "is_throttled": is_throttled,
            "active_throttle_reasons": sample_reasons,
        })

    return {
        "present": True,
        "telemetry_path": str(path),
        "sample_count": len(samples),
        "unavailable_count": unavailable_count,
        "throttling_detected": len(active_reasons) > 0,
        "throttled_sample_count": len(throttled_indices),
        "throttled_indices": throttled_indices,
        "active_throttle_reasons": active_reasons,
        "temperature_range_c": _metric_range([s["temperature_gpu"] for s in samples]),
        "utilization_range_pct": _metric_range([s["utilization_gpu_pct"] for s in samples]),
        "graphics_clock_range_mhz": _metric_range([s["clocks_graphics_mhz"] for s in samples]),
        "memory_clock_range_mhz": _metric_range([s["clocks_memory_mhz"] for s in samples]),
        "power_draw_range_w": _metric_range([s["power_draw_w"] for s in samples]),
        "samples": samples,
    }


def _reshape_square_matrix(flat: List[float]) -> Tuple[int, List[List[float]]]:
    """Reshape a flat row-major rank*rank vector into a 2D matrix."""
    if not flat:
        return 0, []
    n = math.isqrt(len(flat))
    if n * n != len(flat):
        return 0, []
    return n, [flat[i * n:(i + 1) * n] for i in range(n)]


def _offdiag_values(matrix: List[List[float]]) -> List[float]:
    """Extract off-diagonal values from a square rank-to-rank matrix."""
    return [
        matrix[r][c]
        for r in range(len(matrix))
        for c in range(len(matrix[r]))
        if r != c
    ]


def parse_topo_probe_json(json_path: Any) -> Dict[str, Any]:
    """Parse topo_probe JSON output into latency/bandwidth vectors and matrices."""
    if not json_path:
        return {"present": False}
    path = Path(json_path)
    if not path.is_file():
        return {"present": False}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return {"present": False, "path": str(path), "error": "Expected JSON object"}

        pcie_lat = [float(x) for x in (data.get("pcie_latency_ns") or [])]
        pcie_bw = [float(x) for x in (data.get("pcie_bandwidth_gbps") or [])]
        mpi_lat = [float(x) for x in (data.get("mpi_latency_ns") or [])]
        mpi_bw = [float(x) for x in (data.get("mpi_bandwidth_gbps") or [])]
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return {"present": False, "path": str(path), "error": str(exc)}

    rank_count, mpi_lat_mat = _reshape_square_matrix(mpi_lat)
    bw_ranks, mpi_bw_mat = _reshape_square_matrix(mpi_bw)
    if rank_count == 0:
        rank_count = bw_ranks

    offdiag_lat = _offdiag_values(mpi_lat_mat)
    offdiag_bw = _offdiag_values(mpi_bw_mat)

    return {
        "present": True,
        "path": str(path),
        "synthetic": data.get("synthetic"),
        "pcie_latency_ns": pcie_lat,
        "pcie_bandwidth_gbps": pcie_bw,
        "mpi_latency_ns": mpi_lat,
        "mpi_bandwidth_gbps": mpi_bw,
        "mpi_rank_count": rank_count,
        "mpi_latency_matrix": mpi_lat_mat,
        "mpi_bandwidth_matrix": mpi_bw_mat,
        "pcie_latency_mean_ns": statistics.mean(pcie_lat) if pcie_lat else None,
        "pcie_bandwidth_mean_gbps": statistics.mean(pcie_bw) if pcie_bw else None,
        "mpi_offdiag_latency_mean_ns": statistics.mean(offdiag_lat) if offdiag_lat else None,
        "mpi_offdiag_bandwidth_mean_gbps": statistics.mean(offdiag_bw) if offdiag_bw else None,
        "numa_distance": data.get("numa_distance"),
        "device_numa_node": data.get("device_numa_node"),
        "memory_contention_factor": data.get("memory_contention_factor"),
        "thermal_tdp_watts": data.get("thermal_tdp_watts"),
        "current_power_watts": data.get("current_power_watts"),
    }


def parse_migration_profile(txt_path: Any) -> Dict[str, Any]:
    """Parse migration_profiler linear cost segment table."""
    if not txt_path:
        return {"present": False, "segments": []}
    path = Path(txt_path)
    if not path.is_file():
        return {"present": False, "segments": []}

    segments: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith("Max_Volume_Bytes"):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    max_vol = int(parts[0])
                    m_val = float(parts[1])
                    b_val = float(parts[2])
                except ValueError:
                    continue
                est_time = b_val + m_val * float(max_vol)
                eff_bw = (1.0 / (m_val * 1e9)) if m_val > 0.0 else None
                segments.append({
                    "max_volume_bytes": max_vol,
                    "m_time_per_byte_s": m_val,
                    "b_latency_s": b_val,
                    "estimated_time_s": est_time,
                    "effective_bandwidth_gbps": eff_bw,
                })
    except OSError as exc:
        return {"present": False, "path": str(path), "segments": [], "error": str(exc)}

    return {
        "present": bool(segments),
        "path": str(path),
        "segments": segments,
    }


def summarize_hardware_profile(runs_dir: Any) -> Dict[str, Any]:
    """Summarize topo_probe_measured.json and migration_profile.txt in runs_dir."""
    if not runs_dir:
        return {
            "present": False,
            "topo_probe": {"present": False},
            "migration_profile": {"present": False, "segments": []},
        }
    runs_path = Path(runs_dir)
    topo_probe = parse_topo_probe_json(runs_path / "topo_probe_measured.json")
    migration_profile = parse_migration_profile(runs_path / "migration_profile.txt")
    return {
        "present": bool(topo_probe.get("present") or migration_profile.get("present")),
        "runs_dir": str(runs_path),
        "topo_probe": topo_probe,
        "migration_profile": migration_profile,
    }


_VTK_BINARY_FORMATS = {
    "float": ("f", 4, False),
    "double": ("d", 8, False),
    "int": ("i", 4, True),
    "unsigned_int": ("I", 4, True),
}


def parse_vtk_structured_points(vtk_path: Any) -> Dict[str, Any]:
    """Parse ASCII or BINARY legacy VTK STRUCTURED_POINTS files."""
    if not vtk_path:
        return {"present": False}
    path = Path(vtk_path)
    if not path.is_file():
        return {"present": False}

    try:
        with open(path, "rb") as handle:
            version_line = handle.readline().decode("utf-8", errors="replace").strip()
            title_line = handle.readline().decode("utf-8", errors="replace").strip()
            format_line = handle.readline().decode("utf-8", errors="replace").strip().upper()
            if not version_line.startswith("# vtk") or format_line not in ("ASCII", "BINARY"):
                return {"present": False, "path": str(path), "error": "Unsupported VTK header"}

            dimensions = (0, 0, 0)
            origin = (0.0, 0.0, 0.0)
            spacing = (1.0, 1.0, 1.0)
            point_count = 0

            while True:
                raw_line = handle.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                parts = line.split()
                keyword = parts[0].upper()
                if keyword == "DIMENSIONS" and len(parts) >= 4:
                    dimensions = (int(parts[1]), int(parts[2]), int(parts[3]))
                elif keyword == "ORIGIN" and len(parts) >= 4:
                    origin = (float(parts[1]), float(parts[2]), float(parts[3]))
                elif keyword == "SPACING" and len(parts) >= 4:
                    spacing = (float(parts[1]), float(parts[2]), float(parts[3]))
                elif keyword == "POINT_DATA" and len(parts) >= 2:
                    point_count = int(parts[1])
                    break

            if point_count <= 0 and all(d > 0 for d in dimensions):
                point_count = dimensions[0] * dimensions[1] * dimensions[2]

            fields: Dict[str, Dict[str, Any]] = {}
            while True:
                raw_line = handle.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                parts = line.split()
                if parts[0].upper() != "SCALARS" or len(parts) < 3:
                    continue

                field_name = parts[1]
                dtype = parts[2].lower()
                ncomp = int(parts[3]) if len(parts) >= 4 else 1
                if ncomp <= 0:
                    raise ValueError(f"Invalid VTK scalar component count: {ncomp}")
                if dtype not in _VTK_BINARY_FORMATS:
                    raise ValueError(f"Unsupported VTK scalar type: {dtype}")
                expected = point_count * ncomp

                # Consume LOOKUP_TABLE line if present
                pos_before = handle.tell()
                next_line = handle.readline().decode("utf-8", errors="replace").strip()
                if not next_line.upper().startswith("LOOKUP_TABLE"):
                    handle.seek(pos_before)

                fmt_code, item_size, is_int = _VTK_BINARY_FORMATS[dtype]
                if format_line == "BINARY":
                    byte_len = expected * item_size
                    payload = handle.read(byte_len)
                    if len(payload) < byte_len:
                        break
                    values = list(struct.unpack(f">{expected}{fmt_code}", payload))
                else:
                    tokens: List[str] = []
                    while len(tokens) < expected:
                        data_line = handle.readline()
                        if not data_line:
                            break
                        tokens.extend(data_line.decode("utf-8", errors="replace").split())
                    if len(tokens) < expected:
                        break
                    conv = int if is_int else float
                    values = [conv(tok) for tok in tokens[:expected]]

                fields[field_name] = {
                    "type": dtype,
                    "components": ncomp,
                    "values": values,
                }
    except (OSError, ValueError, struct.error) as exc:
        return {"present": False, "path": str(path), "error": str(exc)}

    return {
        "present": bool(fields) and point_count > 0,
        "path": str(path),
        "title": title_line,
        "format": format_line,
        "dimensions": dimensions,
        "origin": origin,
        "spacing": spacing,
        "point_count": point_count,
        "fields": fields,
    }


def extract_vtk_slice(
    vtk_data: Dict[str, Any],
    field_name: Optional[str] = None,
    axis: str = "z",
    index: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract a 2D spatial slice [rows][cols] (component 0 for multi-component fields)."""
    fields = vtk_data.get("fields") or {}
    if not fields:
        raise ValueError("No scalar fields available in VTK data")

    chosen_field = field_name if field_name in fields else next(iter(fields))
    field_info = fields[chosen_field]
    values = field_info["values"]
    ncomp = int(field_info.get("components", 1))
    nx, ny, nz = vtk_data.get("dimensions", (0, 0, 0))
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError("Invalid VTK grid dimensions")
    if ncomp <= 0:
        raise ValueError(f"Invalid VTK scalar component count: {ncomp}")
    expected_len = nx * ny * nz * ncomp
    if len(values) != expected_len:
        raise ValueError(
            f"Invalid VTK scalar buffer length for '{chosen_field}': expected {expected_len}, got {len(values)}"
        )

    def _scalar_at(x: int, y: int, z: int) -> float:
        return float(values[(x + nx * (y + ny * z)) * ncomp])

    axis_lower = axis.lower()
    if axis_lower == "z":
        slice_idx = nz // 2 if index is None else max(0, min(nz - 1, index))
        grid = [
            [_scalar_at(x, y, slice_idx) for x in range(nx)]
            for y in range(ny)
        ]
    elif axis_lower == "y":
        slice_idx = ny // 2 if index is None else max(0, min(ny - 1, index))
        grid = [
            [_scalar_at(x, slice_idx, z) for x in range(nx)]
            for z in range(nz)
        ]
    elif axis_lower == "x":
        slice_idx = nx // 2 if index is None else max(0, min(nx - 1, index))
        grid = [
            [_scalar_at(slice_idx, y, z) for y in range(ny)]
            for z in range(nz)
        ]
    else:
        raise ValueError(f"Unsupported slice axis: {axis}")

    flat = [v for row in grid for v in row]
    finite = [v for v in flat if math.isfinite(v)]
    return {
        "field": chosen_field,
        "axis": axis_lower,
        "slice_index": slice_idx,
        "shape": (len(grid), len(grid[0]) if grid else 0),
        "grid": grid,
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
        "mean": statistics.mean(finite) if finite else None,
        "finite_count": len(finite),
        "total_count": len(flat),
    }


def _summarize_vtk_suite(suite_dir: Path, preferred_fields: Tuple[str, ...]) -> Dict[str, Any]:
    """Summarize all .vtk files for one example snapshot suite (his or cardiac)."""
    if not suite_dir.is_dir():
        return {"present": False, "snapshot_count": 0, "files": []}

    vtk_files = sorted(
        p for p in suite_dir.iterdir()
        if p.is_file() and p.suffix == ".vtk" and p.stat().st_size > 0
    )
    if not vtk_files:
        return {"present": False, "snapshot_count": 0, "files": []}

    latest_path = vtk_files[-1]
    parsed = parse_vtk_structured_points(latest_path)
    fields = list((parsed.get("fields") or {}).keys())
    selected_field = next((f for f in preferred_fields if f in fields), fields[0] if fields else None)
    slice_data = extract_vtk_slice(parsed, field_name=selected_field, axis="z") if selected_field and parsed.get("present") else None

    return {
        "present": bool(parsed.get("present")),
        "snapshot_count": len(vtk_files),
        "files": [p.name for p in vtk_files],
        "latest_file": latest_path.name,
        "latest_path": str(latest_path),
        "title": parsed.get("title"),
        "format": parsed.get("format"),
        "dimensions": parsed.get("dimensions"),
        "fields": fields,
        "selected_field": selected_field,
        "slice_z": slice_data,
    }


def summarize_vtk_snapshots(runs_dir: Any) -> Dict[str, Any]:
    """Summarize preserved his_snapshots and cardiac_snapshots .vtk files in runs_dir."""
    empty_suites = {
        "his": {"present": False, "snapshot_count": 0, "files": []},
        "cardiac": {"present": False, "snapshot_count": 0, "files": []},
    }
    if not runs_dir:
        return {"present": False, "suites": empty_suites}

    vtk_root = Path(runs_dir) / "vtk_snapshots"
    suites = {
        "his": _summarize_vtk_suite(vtk_root / "his", ("A_antigen", "MR_resting_macrophage", "device")),
        "cardiac": _summarize_vtk_suite(vtk_root / "cardiac", ("Vm", "Cai", "activation_time", "device")),
    }
    return {
        "present": any(s["present"] for s in suites.values()),
        "vtk_snapshots_dir": str(vtk_root),
        "suites": suites,
    }


def _load_colab_status(runs_dir: Any) -> Optional[Dict[str, Any]]:
    """Load colab_status.json if present and valid."""
    if not runs_dir:
        return None
    status_path = Path(runs_dir) / "colab_status.json"
    if not status_path.is_file():
        return None
    try:
        with open(status_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _cmp_opt_float(value: Any) -> Optional[float]:
    if value is None or value == "" or value == "NA":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _cmp_opt_int(value: Any) -> Any:
    f = _cmp_opt_float(value)
    if f is None or not f.is_integer():
        return value
    return int(f)


def _cmp_median(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(statistics.median(vals))


def _read_comparative_csv(runs_path: Path, name: str) -> List[Dict[str, str]]:
    path = runs_path / name
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    except (OSError, ValueError):
        return []


def load_comparative_artifacts(runs_dir: Any) -> Dict[str, Any]:
    """Load normalized comparative artifacts (samples, projections, summary,
    manifest) from a runs directory. Measured vs. modeled artifacts stay
    separated; every row carries a value_domain label."""
    if not runs_dir:
        return _empty_comparative_artifacts(None)
    runs_path = Path(runs_dir)
    if not runs_path.is_dir():
        return _empty_comparative_artifacts(str(runs_path))

    manifest: Dict[str, Any] = {}
    manifest_path = runs_path / "comparative_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}

    samples = _read_comparative_csv(runs_path, "comparative_samples.csv")
    projections = _read_comparative_csv(runs_path, "network_projections.csv")

    # Join projections to samples so modeled rows carry workload/policy/ranks/
    # device/variant for pairing with measured groups (without mutating samples).
    sample_by_id = {s.get("sample_id"): s for s in samples}
    for p in projections:
        sample = sample_by_id.get(p.get("sample_id"), {})
        p["workload"] = sample.get("workload", "NA")
        p["policy"] = sample.get("policy", "NA")
        p["device"] = sample.get("device", "NA")
        p["ranks"] = _cmp_opt_int(sample.get("ranks"))
        p["variant"] = sample.get("variant", p.get("variant", "NA"))

    summary: Dict[str, Any] = {}
    summary_path = runs_path / "comparative_summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = {}

    feedback_bias_note = manifest.get("feedback_bias_note", FEEDBACK_BIAS_NOTE)
    boundary_note = manifest.get("boundary_note", BOUNDARY_NOTE)
    available = bool(samples or projections or summary or manifest)

    return {
        "available": available,
        "runs_dir": str(runs_path),
        "manifest": manifest,
        "samples": samples,
        "projections": projections,
        "summary": summary,
        "sample_count": len(samples),
        "projection_count": len(projections),
        "feedback_bias_note": feedback_bias_note,
        "boundary_note": boundary_note,
    }


def _empty_comparative_artifacts(runs_dir: Optional[str]) -> Dict[str, Any]:
    return {
        "available": False,
        "runs_dir": runs_dir,
        "manifest": {},
        "samples": [],
        "projections": [],
        "summary": {},
        "sample_count": 0,
        "projection_count": 0,
        "feedback_bias_note": FEEDBACK_BIAS_NOTE,
        "boundary_note": BOUNDARY_NOTE,
    }


def summarize_comparative_measured_vs_modeled(
    samples: Sequence[Dict[str, Any]],
    projections: Sequence[Dict[str, Any]],
    manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pair measured (measured_real) wall-time medians with modeled
    (modeled) t_projected_s medians per (workload, policy, ranks, device,
    profile_name). Returns labeled rows; never emits a winner/better/worse
    verdict."""
    manifest = manifest or {}
    feedback_bias_note = manifest.get("feedback_bias_note", FEEDBACK_BIAS_NOTE)
    boundary_note = manifest.get("boundary_note", BOUNDARY_NOTE)

    measured: Dict[Tuple[Any, ...], List[Optional[float]]] = {}
    for s in samples:
        if str(s.get("phase", "")).lower() == "warmup":
            continue
        if str(s.get("timed", "")).lower() not in ("1", "true", "yes", ""):
            continue
        key = (
            s.get("workload", "NA"),
            s.get("policy", "NA"),
            _cmp_opt_int(s.get("ranks")),
            s.get("device", "NA"),
        )
        measured.setdefault(key, []).append(_cmp_opt_float(s.get("wall_time_s")))

    modeled: Dict[Tuple[Any, ...], List[Optional[float]]] = {}
    for p in projections:
        key = (
            p.get("workload", "NA"),
            p.get("policy", "NA"),
            _cmp_opt_int(p.get("ranks")),
            p.get("device", "NA"),
            p.get("profile_name", "NA"),
        )
        modeled.setdefault(key, []).append(_cmp_opt_float(p.get("t_projected_s")))

    measured_medians = {k: _cmp_median(v) for k, v in measured.items()}
    modeled_medians = {k: _cmp_median(v) for k, v in modeled.items()}

    profile_names = sorted({k[4] for k in modeled})
    rows: List[Dict[str, Any]] = []
    for (workload, policy, ranks, device), mwall in measured_medians.items():
        for profile in profile_names:
            mkey = (workload, policy, ranks, device, profile)
            rows.append({
                "workload": workload,
                "policy": policy,
                "ranks": ranks,
                "device": device,
                "profile_name": profile,
                "measured_wall_time_s": mwall,
                "modeled_t_projected_s": modeled_medians.get(mkey),
                "measured_value_domain": "measured_real",
                "modeled_value_domain": "modeled",
            })

    return {
        "measured_vs_modeled": rows,
        "feedback_bias_note": feedback_bias_note,
        "boundary_note": boundary_note,
        "measured_group_count": len(measured_medians),
        "modeled_group_count": len(modeled_medians),
    }


def build_comparative_visualization_report(runs_dir: Any) -> Dict[str, Any]:
    """End-to-end report consuming normalized comparative artifacts with
    measured-vs-modeled labels, feedback-bias and boundary notes, and no
    automatic verdict."""
    art = load_comparative_artifacts(runs_dir)
    manifest = art.get("manifest", {})
    sm = summarize_comparative_measured_vs_modeled(
        art.get("samples", []), art.get("projections", []), manifest=manifest
    )
    return {
        "available": art["available"],
        "runs_dir": art.get("runs_dir"),
        "feedback_bias_note": art.get("feedback_bias_note"),
        "boundary_note": art.get("boundary_note"),
        "comparative_artifacts": art,
        "measured_vs_modeled": sm.get("measured_vs_modeled", []),
        "measured_group_count": sm.get("measured_group_count", 0),
        "modeled_group_count": sm.get("modeled_group_count", 0),
    }


def build_validation_visualization_report(
    runs_dir: Any,
    use_super_job_analyzer: bool = False,
) -> Dict[str, Any]:
    """Build combined visualization summary report for a Pre-Cluster Validation RUNS_DIR."""
    phase3 = summarize_phase3_benchmarks(runs_dir, use_super_job_analyzer=use_super_job_analyzer)
    telemetry = summarize_telemetry(Path(runs_dir) / "hardware_telemetry.log") if runs_dir else summarize_telemetry(None)
    hardware = summarize_hardware_profile(runs_dir)
    vtk = summarize_vtk_snapshots(runs_dir)
    status = _load_colab_status(runs_dir)

    present = any([
        phase3.get("present"),
        telemetry.get("present"),
        hardware.get("present"),
        vtk.get("present"),
        status is not None,
    ])
    return {
        "present": present,
        "runs_dir": str(runs_dir) if runs_dir else None,
        "operational_boundary": ADR_0002_BOUNDARY_NOTE,
        "colab_status": status,
        "phase3_benchmarks": phase3,
        "telemetry": telemetry,
        "hardware_profile": hardware,
        "vtk_snapshots": vtk,
    }


def _cli_inspect_telemetry(telemetry_path: Path) -> int:
    """Print 4-line telemetry summary consumed by colab/run_validation.sh."""
    summary = summarize_telemetry(telemetry_path)
    reasons = summary["active_throttle_reasons"]
    throttled = summary["throttling_detected"]
    probe_missing = False
    if not throttled and summary.get("sample_count", 0) == 0 and telemetry_path.is_file():
        probe_missing = "reason=probe_script_missing" in telemetry_path.read_text(
            encoding="utf-8", errors="ignore"
        )
    if throttled:
        warning = (
            f"WARNING: Active GPU clock throttling detected: {', '.join(reasons)}"
        )
    elif probe_missing:
        warning = "WARNING: Telemetry unavailable (probe script missing)."
    else:
        warning = ""
    print(summary["sample_count"])
    print("true" if throttled else "false")
    print(json.dumps(reasons))
    print(warning)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for shared validation helper tasks."""
    parser = argparse.ArgumentParser(description="Colab Pre-Cluster Validation artifact helpers.")
    parser.add_argument(
        "--inspect-telemetry",
        type=Path,
        help="Inspect hardware_telemetry.log and emit summary lines for run_validation.sh.",
    )
    args = parser.parse_args(argv)
    if args.inspect_telemetry is not None:
        return _cli_inspect_telemetry(args.inspect_telemetry)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
