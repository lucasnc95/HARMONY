"""Pure-stdlib schedule builder and summary aggregator for comparative Colab Pre-Cluster Validation.

Supports:
- Scaled-for-Colab configurations of all five scientific workloads (his, ocean, lu, map, cardiac)
  plus kneighbor and leanmd across configurable MPI rank counts and heterogeneous GPU+CPU OpenCL.
- Comparing baseline policies (off, static_threshold, static_profiled, dynamic_threshold,
  dynamic_profiled) against adaptive, with optional A/B binary comparison via --baseline-ref.
- Untimed warm-up followed by paired Unprofiled Repetitions using Rotated Matrix or policy A/B/A Test ordering.
- Structured CSV and JSON summary artifacts capturing wall_time_s, migration_count, bytes_moved,
  peak_step_time_s, and numerical verification status.

Designed for offline deterministic testing (no GPU or matplotlib dependency).
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

COLAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = COLAB_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

try:
    from visualize_validation import ADR_0002_BOUNDARY_NOTE
except ImportError:
    ADR_0002_BOUNDARY_NOTE = (
        "ADR-0002 Operational Boundary: Pre-Cluster Validation executes on a single-node "
        "virtualized Colab GPU with oversubscribed MPI ranks. Visualizations inspect "
        "functional correctness, hardware probing, and snapshot integrity only; they "
        "cannot substitute multi-node PBS cluster evaluations or support cluster "
        "scalability or speedup claims."
    )

SCHEMA_VERSION = "1.0"
SUMMARY_CSV_NAME = "comparative_summary.csv"
SUMMARY_JSON_NAME = "comparative_summary.json"
MANIFEST_JSON_NAME = "comparative_manifest.json"

ALL_WORKLOADS: Tuple[str, ...] = ("his", "ocean", "lu", "map", "cardiac", "kneighbor", "leanmd")
ALL_POLICIES: Tuple[str, ...] = (
    "off",
    "static_threshold",
    "static_profiled",
    "dynamic_threshold",
    "dynamic_profiled",
    "adaptive",
)
BASELINE_POLICIES: Tuple[str, ...] = (
    "off",
    "static_threshold",
    "static_profiled",
    "dynamic_threshold",
    "dynamic_profiled",
)
VALID_DEVICES: Tuple[str, ...] = ("all", "gpu", "cpu")
VALID_ORDERS: Tuple[str, ...] = ("rotated", "aba")
VALID_SCALES: Tuple[str, ...] = ("small", "medium", "large")
VALID_ALGOS: Tuple[str, ...] = ("erad", "hwtopolb")
VALID_STENCIL_IMPLS: Tuple[str, ...] = ("harmony", "both")

POLICY_TO_EXAMPLE_ARGS: Dict[str, List[str]] = {
    "off": ["--balance-mode", "off"],
    "static_threshold": ["--balance-mode", "static", "--balance-strategy", "threshold"],
    "static_profiled": ["--balance-mode", "static", "--balance-strategy", "profiled"],
    "dynamic_threshold": ["--balance-mode", "dynamic", "--balance-strategy", "threshold"],
    "dynamic_profiled": ["--balance-mode", "dynamic", "--balance-strategy", "profiled"],
    "adaptive": ["--balance-mode", "adaptive"],
}

# Scaled-for-Colab presets chosen so a full single-VM GPU+CPU suite completes in minutes.
SCALE_PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "small": {
        "his": {"x": 8, "y": 8, "z": 40, "iterations": 60, "interval": 15, "warmup": 5, "threshold": 0.001},
        "ocean": {"nx": 256, "ny": 256, "iterations": 40, "interval": 10, "warmup": 5, "threshold": 0.0001},
        "lu": {
            "nx": 256, "ny": 256, "iterations": 40, "interval": 10, "warmup": 5,
            "flop_repeat": 4, "chains": 4, "threshold": 0.0001,
        },
        "map": {
            "n": 250003, "iterations": 40, "interval": 10, "warmup": 5,
            "flop_repeat": 4, "threshold": 0.0001,
        },
        "cardiac": {"nx": 4, "ny": 4, "nz": 48, "time": 20.0, "interval": 20, "warmup": 5, "threshold": 0.01},
        "kneighbor": {"n": 50000, "iterations": 30, "interval": 5, "warmup": 5},
        "leanmd": {"n": 50000, "iterations": 30, "interval": 5, "warmup": 5},
    },
    "medium": {
        "his": {"x": 16, "y": 16, "z": 64, "iterations": 80, "interval": 20, "warmup": 10, "threshold": 0.001},
        "ocean": {"nx": 512, "ny": 512, "iterations": 60, "interval": 15, "warmup": 10, "threshold": 0.0001},
        "lu": {
            "nx": 509, "ny": 331, "iterations": 60, "interval": 15, "warmup": 10,
            "flop_repeat": 4, "chains": 4, "threshold": 0.0001,
        },
        "map": {
            "n": 1000003, "iterations": 60, "interval": 15, "warmup": 10,
            "flop_repeat": 4, "threshold": 0.0001,
        },
        "cardiac": {"nx": 6, "ny": 6, "nz": 64, "time": 40.0, "interval": 40, "warmup": 10, "threshold": 0.01},
        "kneighbor": {"n": 100000, "iterations": 50, "interval": 10, "warmup": 10},
        "leanmd": {"n": 100000, "iterations": 50, "interval": 10, "warmup": 10},
    },
    "large": {
        "his": {"x": 24, "y": 24, "z": 96, "iterations": 120, "interval": 20, "warmup": 10, "threshold": 0.001},
        "ocean": {"nx": 1024, "ny": 1024, "iterations": 100, "interval": 20, "warmup": 10, "threshold": 0.0001},
        "lu": {
            "nx": 1021, "ny": 661, "iterations": 80, "interval": 20, "warmup": 10,
            "flop_repeat": 4, "chains": 4, "threshold": 0.0001,
        },
        "map": {
            "n": 2000003, "iterations": 80, "interval": 20, "warmup": 10,
            "flop_repeat": 4, "threshold": 0.0001,
        },
        "cardiac": {"nx": 8, "ny": 8, "nz": 96, "time": 80.0, "interval": 50, "warmup": 10, "threshold": 0.01},
        "kneighbor": {"n": 200000, "iterations": 80, "interval": 10, "warmup": 10},
        "leanmd": {"n": 200000, "iterations": 80, "interval": 10, "warmup": 10},
    },
}

SUMMARY_CSV_COLUMNS: Tuple[str, ...] = (
    "sample_id",
    "workload",
    "variant",
    "git_ref",
    "policy",
    "algo",
    "ranks",
    "device",
    "order_mode",
    "repetition",
    "aba_slot",
    "seed",
    "run_index",
    "wall_time_s",
    "migration_count",
    "bytes_moved",
    "peak_step_time_s",
    "migration_time_s",
    "verification_status",
    "verification_detail",
    "exit_code",
)


def _split_csv_arg(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _validate_choice_list(values: Sequence[str], valid: Sequence[str], label: str) -> List[str]:
    if not values:
        raise ValueError(f"{label} must not be empty")
    result: List[str] = []
    for v in values:
        if v not in valid:
            raise ValueError(f"Unknown {label} value '{v}' (expected one of: {', '.join(valid)})")
        if v not in result:
            result.append(v)
    return result


def _resolve_binary(workload: str, bin_dir: str, examples_dir: str) -> Tuple[str, str]:
    """Return (binary_path, workload_kind) where kind is 'example' or 'benchmark'."""
    if workload == "his":
        return str(Path(examples_dir) / "his" / "bin" / "his"), "example"
    if workload in ("ocean", "lu", "map"):
        return str(Path(examples_dir) / "stencil2d" / "bin" / "stencil2d"), "example"
    if workload == "cardiac":
        return str(Path(examples_dir) / "cardiac_tissue" / "bin" / "cardiac_tissue"), "example"
    if workload in ("kneighbor", "leanmd"):
        return str(Path(bin_dir) / workload), "benchmark"
    raise ValueError(f"Unknown workload: {workload}")


def _build_command(
    *,
    workload: str,
    binary: str,
    kind: str,
    policy: str,
    algo: str,
    ranks: int,
    device: str,
    seed: int,
    scale: str,
    sample_dir: Path,
    launcher: str,
    stats_interval: int,
    stencil_impl: str,
    is_warmup: bool,
    profiling_file: Optional[str],
    iterations_override: Optional[int],
    interval_override: Optional[int],
    warmup_iters_override: Optional[int],
    n_override: Optional[int],
) -> Tuple[List[str], Dict[str, str]]:
    """Build MPI command line and expected artifact paths for one sample."""
    spec = dict(SCALE_PRESETS[scale][workload])
    iters = iterations_override if iterations_override is not None else spec.get("iterations", 0)
    if is_warmup:
        if workload == "cardiac":
            spec["time"] = float(warmup_iters_override) if warmup_iters_override is not None else max(2.0, float(spec["time"]) * 0.25)
        elif warmup_iters_override is not None:
            iters = warmup_iters_override
        else:
            iters = max(4, min(iters, 10))
    interval = interval_override if interval_override is not None else spec["interval"]
    warmup_probe = min(spec.get("warmup", 0), max(0, int(iters) - 1)) if (kind == "example" and workload != "cardiac") else spec.get("warmup", 0)
    if workload == "cardiac" and is_warmup:
        warmup_probe = 0

    report_csv = str(sample_dir / "report.csv")
    execution_report = str(sample_dir / "execution_report.json")
    output_csv = str(sample_dir / "steps.csv")
    artifacts: Dict[str, str] = {
        "log": str(sample_dir / "run.log"),
        "report_csv": report_csv,
        "meta_json": str(sample_dir / "meta.json"),
    }

    cmd: List[str] = [launcher, "--allow-run-as-root", "--oversubscribe", "-np", str(ranks), binary]
    if kind == "example":
        artifacts["execution_report"] = execution_report
        if workload == "his":
            cmd.extend([
                "--x", str(spec["x"]),
                "--y", str(spec["y"]),
                "--z", str(spec["z"]),
                "--iterations", str(iters),
                "--rebalance-interval", str(interval),
                "--balance-warmup", str(warmup_probe),
                "--rebalance-threshold", str(spec["threshold"]),
            ])
        elif workload in ("ocean", "lu", "map"):
            cmd.extend([
                "--impl", stencil_impl,
                "--kernel", workload,
                "--iters", str(iters),
                "--rebalance-interval", str(interval),
                "--balance-warmup", str(warmup_probe),
                "--rebalance-threshold", str(spec["threshold"]),
            ])
            if workload == "map":
                n_val = n_override if n_override is not None else spec["n"]
                cmd.extend(["--n", str(n_val), "--flop-repeat", str(spec["flop_repeat"])])
            else:
                cmd.extend(["--nx", str(spec["nx"]), "--ny", str(spec["ny"])])
                if workload == "lu":
                    cmd.extend(["--flop-repeat", str(spec["flop_repeat"]), "--chains", str(spec["chains"])])
        elif workload == "cardiac":
            cardiac_time = float(spec["time"])
            cmd.extend([
                "--nx", str(spec["nx"]),
                "--ny", str(spec["ny"]),
                "--nz", str(spec["nz"]),
                "--time", str(cardiac_time),
                "--rebalance-interval", str(interval),
                "--balance-warmup", str(warmup_probe),
                "--rebalance-threshold", str(spec["threshold"]),
                "--check", "0" if is_warmup else "1",
            ])

        cmd.extend(POLICY_TO_EXAMPLE_ARGS[policy])
        cmd.extend([
            "--device", device,
            "--stats-interval", str(max(1, stats_interval)),
            "--report-csv", report_csv,
            "--execution-report", execution_report,
        ])
        if profiling_file and policy.endswith("_profiled"):
            cmd.extend(["--profiling-file", profiling_file])
    else:
        artifacts["output_csv"] = output_csv
        n_val = n_override if n_override is not None else spec["n"]
        cmd.extend([
            "--n", str(n_val),
            "--iterations", str(iters),
            "--balance-interval", str(interval),
            "--warmup", str(warmup_probe),
            "--balance-algo", algo,
            "--balance-mode", policy,
            "--seed", str(seed),
            "--device", device,
            "--output-csv", output_csv,
            "--report-csv", report_csv,
        ])
        if profiling_file and policy.endswith("_profiled"):
            cmd.extend(["--profiling-file", profiling_file])

    return cmd, artifacts


def _build_arm_list(
    *,
    policies: Sequence[str],
    baseline_ref: Optional[str],
    candidate_ref: str,
    baseline_policies: Optional[Sequence[str]],
    candidate_policies: Optional[Sequence[str]],
) -> List[Tuple[str, str, str]]:
    """Return ordered list of (variant, git_ref, policy) arms."""
    if not baseline_ref:
        return [("current", candidate_ref, p) for p in policies]

    b_pols = list(baseline_policies) if baseline_policies is not None else [p for p in policies if p != "adaptive"]
    c_pols = list(candidate_policies) if candidate_policies is not None else list(policies)
    arms: List[Tuple[str, str, str]] = []
    for p in b_pols:
        arms.append(("baseline", baseline_ref, p))
    for p in c_pols:
        arms.append(("candidate", candidate_ref, p))
    if not arms:
        raise ValueError("No arms generated for baseline-vs-candidate comparison")
    return arms


def _order_arms_for_repetition(
    arms: Sequence[Tuple[str, str, str]],
    order: str,
    repetition: int,
) -> List[Tuple[str, str, str, str]]:
    """Return list of (variant, git_ref, policy, aba_slot) for one repetition."""
    if order == "rotated":
        shift = repetition % len(arms)
        rotated = list(arms[shift:]) + list(arms[:shift])
        return [(v, g, p, "") for v, g, p in rotated]

    # Policy A/B/A Test ordering (distinct from GLOSSARY ERAD -> HWTOPOLB -> ERAD A/B/A):
    # pair each baseline arm (A) with the target adaptive arm (B) as A1 -> B -> A2.
    # If no adaptive arm is present, alternate the first two arms as A1 -> B -> A2.
    adaptive_arms = [a for a in arms if a[2] == "adaptive"]
    baseline_arms = [a for a in arms if a[2] != "adaptive"]
    if adaptive_arms and baseline_arms:
        b_arm = adaptive_arms[-1]
        ordered: List[Tuple[str, str, str, str]] = []
        for a_arm in baseline_arms:
            ordered.append((a_arm[0], a_arm[1], a_arm[2], "A1"))
            ordered.append((b_arm[0], b_arm[1], b_arm[2], "B"))
            ordered.append((a_arm[0], a_arm[1], a_arm[2], "A2"))
        return ordered
    if len(arms) >= 2:
        a_arm, b_arm = arms[0], arms[1]
        return [
            (a_arm[0], a_arm[1], a_arm[2], "A1"),
            (b_arm[0], b_arm[1], b_arm[2], "B"),
            (a_arm[0], a_arm[1], a_arm[2], "A2"),
        ]
    a_arm = arms[0]
    return [(a_arm[0], a_arm[1], a_arm[2], "A1")]


def build_comparative_manifest(
    *,
    runs_dir: str,
    workloads: Sequence[str] = ALL_WORKLOADS,
    policies: Sequence[str] = ALL_POLICIES,
    ranks: Sequence[int] = (1, 2),
    device: str = "all",
    algos: Sequence[str] = ("erad",),
    order: str = "rotated",
    repetitions: int = 3,
    scale: str = "small",
    base_seed: int = 42,
    bin_dir: Optional[str] = None,
    examples_dir: Optional[str] = None,
    launcher: str = "mpirun",
    stats_interval: int = 10,
    stencil_impl: str = "both",
    profiling_file: Optional[str] = None,
    baseline_ref: Optional[str] = None,
    candidate_ref: str = "HEAD",
    baseline_bin_dir: Optional[str] = None,
    baseline_examples_dir: Optional[str] = None,
    baseline_policies: Optional[Sequence[str]] = None,
    candidate_policies: Optional[Sequence[str]] = None,
    iterations_override: Optional[int] = None,
    interval_override: Optional[int] = None,
    warmup_iters_override: Optional[int] = None,
    n_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate the complete comparative Pre-Cluster Validation execution manifest."""
    w_list = _validate_choice_list(workloads, ALL_WORKLOADS, "workload")
    p_list = _validate_choice_list(policies, ALL_POLICIES, "policy")
    a_list = _validate_choice_list(algos, VALID_ALGOS, "algo")
    if device not in VALID_DEVICES:
        raise ValueError(f"Unknown device '{device}' (expected one of: {', '.join(VALID_DEVICES)})")
    if order not in VALID_ORDERS:
        raise ValueError(f"Unknown order '{order}' (expected one of: {', '.join(VALID_ORDERS)})")
    if scale not in VALID_SCALES:
        raise ValueError(f"Unknown scale '{scale}' (expected one of: {', '.join(VALID_SCALES)})")
    if stencil_impl not in VALID_STENCIL_IMPLS:
        raise ValueError(f"Unknown stencil_impl '{stencil_impl}' (expected one of: {', '.join(VALID_STENCIL_IMPLS)})")
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    r_list = [int(r) for r in ranks]
    if not r_list or any(r < 1 for r in r_list):
        raise ValueError("ranks must contain positive integers")

    b_pols = (
        _validate_choice_list(baseline_policies, ALL_POLICIES, "baseline_policy")
        if baseline_policies is not None
        else None
    )
    c_pols = (
        _validate_choice_list(candidate_policies, ALL_POLICIES, "candidate_policy")
        if candidate_policies is not None
        else None
    )

    resolved_bin = bin_dir or str(REPO_ROOT / "bin")
    resolved_examples = examples_dir or str(REPO_ROOT / "examples")
    resolved_base_bin = baseline_bin_dir or str(Path(runs_dir) / "baseline_worktree" / "bin")
    resolved_base_examples = baseline_examples_dir or str(Path(runs_dir) / "baseline_worktree" / "examples")

    arms = _build_arm_list(
        policies=p_list,
        baseline_ref=baseline_ref,
        candidate_ref=candidate_ref,
        baseline_policies=b_pols,
        candidate_policies=c_pols,
    )

    runs_path = Path(runs_dir)
    samples: List[Dict[str, Any]] = []
    run_index = 0

    for workload in w_list:
        is_bench = workload in ("kneighbor", "leanmd")
        wl_algos = a_list if is_bench else ["default"]
        for np_val in r_list:
            for algo in wl_algos:
                # 1. Untimed warm-up per (workload, ranks, algo) group before any timed Unprofiled Repetition.
                w_variant, w_ref, w_policy = arms[0]
                w_bin_dir = resolved_base_bin if w_variant == "baseline" else resolved_bin
                w_ex_dir = resolved_base_examples if w_variant == "baseline" else resolved_examples
                w_binary, w_kind = _resolve_binary(workload, w_bin_dir, w_ex_dir)
                w_sample_id = f"warmup_{workload}_np{np_val}_{algo}_{w_variant}_{w_policy}"
                w_dir = runs_path / "samples" / w_sample_id
                w_cmd, w_artifacts = _build_command(
                    workload=workload,
                    binary=w_binary,
                    kind=w_kind,
                    policy=w_policy,
                    algo=algo,
                    ranks=np_val,
                    device=device,
                    seed=base_seed,
                    scale=scale,
                    sample_dir=w_dir,
                    launcher=launcher,
                    stats_interval=stats_interval,
                    stencil_impl=stencil_impl,
                    is_warmup=True,
                    profiling_file=profiling_file,
                    iterations_override=iterations_override,
                    interval_override=interval_override,
                    warmup_iters_override=warmup_iters_override,
                    n_override=n_override,
                )
                samples.append({
                    "run_index": run_index,
                    "sample_id": w_sample_id,
                    "phase": "warmup",
                    "timed": False,
                    "workload": workload,
                    "workload_kind": w_kind,
                    "variant": w_variant,
                    "git_ref": w_ref,
                    "policy": w_policy,
                    "algo": algo,
                    "ranks": np_val,
                    "device": device,
                    "order_mode": order,
                    "repetition": -1,
                    "aba_slot": "",
                    "seed": base_seed,
                    "binary": w_binary,
                    "command": w_cmd,
                    "sample_dir": str(w_dir),
                    "artifacts": w_artifacts,
                })
                run_index += 1

                # 2. Paired Unprofiled Repetitions in Rotated Matrix or policy A/B/A Test order.
                for rep in range(repetitions):
                    rep_seed = base_seed + rep
                    seq = _order_arms_for_repetition(arms, order, rep)
                    for slot_idx, (variant, git_ref, policy, aba_slot) in enumerate(seq):
                        v_bin_dir = resolved_base_bin if variant == "baseline" else resolved_bin
                        v_ex_dir = resolved_base_examples if variant == "baseline" else resolved_examples
                        binary, kind = _resolve_binary(workload, v_bin_dir, v_ex_dir)
                        suffix = f"_{aba_slot}" if aba_slot else f"_s{slot_idx}"
                        sample_id = f"{workload}_np{np_val}_{algo}_{variant}_{policy}_r{rep}{suffix}"
                        s_dir = runs_path / "samples" / sample_id
                        cmd, artifacts = _build_command(
                            workload=workload,
                            binary=binary,
                            kind=kind,
                            policy=policy,
                            algo=algo,
                            ranks=np_val,
                            device=device,
                            seed=rep_seed,
                            scale=scale,
                            sample_dir=s_dir,
                            launcher=launcher,
                            stats_interval=stats_interval,
                            stencil_impl=stencil_impl,
                            is_warmup=False,
                            profiling_file=profiling_file,
                            iterations_override=iterations_override,
                            interval_override=interval_override,
                            warmup_iters_override=warmup_iters_override,
                            n_override=n_override,
                        )
                        samples.append({
                            "run_index": run_index,
                            "sample_id": sample_id,
                            "phase": "timed",
                            "timed": True,
                            "workload": workload,
                            "workload_kind": kind,
                            "variant": variant,
                            "git_ref": git_ref,
                            "policy": policy,
                            "algo": algo,
                            "ranks": np_val,
                            "device": device,
                            "order_mode": order,
                            "repetition": rep,
                            "aba_slot": aba_slot,
                            "seed": rep_seed,
                            "binary": binary,
                            "command": cmd,
                            "sample_dir": str(s_dir),
                            "artifacts": artifacts,
                        })
                        run_index += 1

    return {
        "schema_version": SCHEMA_VERSION,
        "environment_boundary": ADR_0002_BOUNDARY_NOTE,
        "runs_dir": str(runs_path),
        "config": {
            "workloads": w_list,
            "policies": p_list,
            "ranks": r_list,
            "device": device,
            "algos": a_list,
            "order": order,
            "repetitions": repetitions,
            "scale": scale,
            "base_seed": base_seed,
            "bin_dir": resolved_bin,
            "examples_dir": resolved_examples,
            "launcher": launcher,
            "stats_interval": stats_interval,
            "stencil_impl": stencil_impl,
            "profiling_file": profiling_file or "",
            "baseline_ref": baseline_ref or "",
            "candidate_ref": candidate_ref,
            "baseline_bin_dir": resolved_base_bin if baseline_ref else "",
            "baseline_examples_dir": resolved_base_examples if baseline_ref else "",
        },
        "summary_artifacts": {
            "manifest_json": str(runs_path / MANIFEST_JSON_NAME),
            "summary_csv": str(runs_path / SUMMARY_CSV_NAME),
            "summary_json": str(runs_path / SUMMARY_JSON_NAME),
        },
        "samples": samples,
    }


def _safe_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_execution_report(path: Path) -> Dict[str, Any]:
    """Parse HARMONY --execution-report JSON into normalized sample metrics."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    run = data.get("run") or {}
    app_results = (data.get("application") or {}).get("results") or {}
    peak_candidates: List[float] = []

    for iv in data.get("intervals") or []:
        iv_wall = _safe_float(iv.get("wall_s"))
        first_it = _safe_int(iv.get("first_iteration"))
        last_it = _safe_int(iv.get("last_iteration"))
        if iv_wall is not None and first_it is not None and last_it is not None:
            n_it = last_it - first_it + 1
            if n_it > 0:
                peak_candidates.append(iv_wall / float(n_it))

    for bal in data.get("balancing") or []:
        for key in ("iteration_s_before", "iteration_s_after"):
            val = _safe_float(bal.get(key))
            if val is not None and val > 0.0:
                peak_candidates.append(val)

    wall_s = _safe_float(run.get("wall_s"))
    iters = _safe_int(run.get("iterations"))
    if not peak_candidates and wall_s is not None and iters and iters > 0:
        peak_candidates.append(wall_s / float(iters))

    return {
        "wall_time_s": wall_s,
        "migration_count": _safe_int(run.get("balancing_applied")),
        "bytes_moved": _safe_int(run.get("bytes_migrated")),
        "migration_time_s": _safe_float(run.get("migration_s")),
        "peak_step_time_s": max(peak_candidates) if peak_candidates else None,
        "application_results": app_results,
    }


def parse_report_csv(path: Path) -> Dict[str, Any]:
    """Parse HARMONY --report-csv multi-section CSV into normalized sample metrics."""
    if not path.is_file():
        return {}
    run_cols: List[str] = []
    run_row: Dict[str, str] = {}
    bal_cols: List[str] = []
    bal_rows: List[Dict[str, str]] = []
    iv_cols: List[str] = []
    iv_rows: List[Dict[str, str]] = []

    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            tag = row[0].strip()
            if tag == "#run":
                run_cols = [c.strip() for c in row[1:]]
            elif tag == "run" and run_cols:
                run_row = dict(zip(run_cols, row[1:]))
            elif tag == "#balance":
                bal_cols = [c.strip() for c in row[1:]]
            elif tag == "balance" and bal_cols:
                bal_rows.append(dict(zip(bal_cols, row[1:])))
            elif tag == "#interval":
                iv_cols = [c.strip() for c in row[1:]]
            elif tag == "interval" and iv_cols:
                iv_rows.append(dict(zip(iv_cols, row[1:])))

    if not run_row and not bal_rows:
        return {}

    mig_count = 0
    bytes_moved = 0
    mig_time = 0.0
    peak_candidates: List[float] = []
    for br in bal_rows:
        applied = _safe_int(br.get("applied")) or 0
        if applied:
            mig_count += 1
            bytes_moved += _safe_int(br.get("bytes_moved")) or 0
            mig_time += _safe_float(br.get("migration_s")) or 0.0
        for key in ("iteration_s_before", "iteration_s_after"):
            val = _safe_float(br.get(key))
            if val is not None and val > 0.0:
                peak_candidates.append(val)

    for ir in iv_rows:
        iv_s = _safe_float(ir.get("interval_s"))
        first_it = _safe_int(ir.get("first_iteration"))
        last_it = _safe_int(ir.get("last_iteration"))
        if iv_s is not None and first_it is not None and last_it is not None:
            n_it = last_it - first_it
            if n_it > 0:
                peak_candidates.append(iv_s / float(n_it))

    probes_applied = _safe_int(run_row.get("warmup_probes_applied"))
    attempts_applied = _safe_int(run_row.get("balance_attempts_applied"))
    if probes_applied is not None and attempts_applied is not None:
        total_applied: Optional[int] = probes_applied + attempts_applied
    elif bal_rows:
        total_applied = mig_count
    else:
        total_applied = None

    run_bytes = _safe_int(run_row.get("bytes_moved"))
    out_bytes: Optional[int] = run_bytes if run_bytes is not None else (bytes_moved if bal_rows else None)
    out_mig_time: Optional[float] = mig_time if bal_rows else None
    wall_s = _safe_float(run_row.get("wall_s"))
    iters = _safe_int(run_row.get("iterations"))
    if not peak_candidates and wall_s is not None and iters and iters > 0:
        peak_candidates.append(wall_s / float(iters))

    return {
        "wall_time_s": wall_s,
        "migration_count": total_applied,
        "bytes_moved": out_bytes,
        "migration_time_s": out_mig_time,
        "peak_step_time_s": max(peak_candidates) if peak_candidates else None,
    }


def parse_benchmark_step_csv(path: Path) -> Dict[str, Any]:
    """Parse kneighbor/leanmd --output-csv to extract exact peak_step_time_s."""
    if not path.is_file():
        return {}
    step_times: List[float] = []
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            val = _safe_float(row.get("step_time_s"))
            if val is not None:
                step_times.append(val)
    if not step_times:
        return {}
    return {
        "step_count": len(step_times),
        "peak_step_time_s": max(step_times),
        "step_time_sum_s": sum(step_times),
    }


def _extract_verification(
    exit_code: Optional[int],
    log_text: str,
    app_results: Dict[str, Any],
) -> Tuple[str, str]:
    """Classify numerical verification status as PASS, FAIL, or UNVERIFIED."""
    details: List[str] = []
    for key in ("Verification", "Checksum", "Conduction velocity", "Activated cells"):
        if key in app_results and app_results[key] not in (None, ""):
            details.append(f"{key}={app_results[key]}")

    ver_text = str(app_results.get("Verification", ""))
    if exit_code is not None and exit_code != 0:
        return "FAIL", f"exit_code={exit_code}" + (f"; {'; '.join(details)}" if details else "")
    if "FAILED" in ver_text or "failed" in ver_text.lower():
        return "FAIL", "; ".join(details) if details else ver_text
    if re.search(r"verification failed|non-finite|\bnan detected\b", log_text, re.IGNORECASE):
        return "FAIL", "log reported verification failure or non-finite value"
    if exit_code == 0:
        return "PASS", "; ".join(details) if details else "exit_code=0"
    return "UNVERIFIED", "missing exit metadata"


def _compute_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "median": round(statistics.median(values), 9),
        "min": round(min(values), 9),
        "max": round(max(values), 9),
    }


def _build_grouped_summary(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (rec["workload"], rec["variant"], rec["git_ref"], rec["policy"], rec["algo"], rec["ranks"], rec["device"])
        groups.setdefault(key, []).append(rec)

    grouped: List[Dict[str, Any]] = []
    for key in sorted(groups.keys()):
        rows = groups[key]
        workload, variant, git_ref, policy, algo, ranks, device = key
        # Exclude FAIL rows from aggregate timing/migration stats so crashed runs
        # do not distort medians or speedup_vs_baseline.
        stats_rows = [r for r in rows if r["verification_status"] != "FAIL"]
        walls = [r["wall_time_s"] for r in stats_rows if r["wall_time_s"] is not None]
        peaks = [r["peak_step_time_s"] for r in stats_rows if r["peak_step_time_s"] is not None]
        migs = [float(r["migration_count"]) for r in stats_rows if r["migration_count"] is not None]
        moved = [float(r["bytes_moved"]) for r in stats_rows if r["bytes_moved"] is not None]
        pass_count = sum(1 for r in rows if r["verification_status"] == "PASS")
        fail_count = sum(1 for r in rows if r["verification_status"] == "FAIL")
        grouped.append({
            "workload": workload,
            "variant": variant,
            "git_ref": git_ref,
            "policy": policy,
            "algo": algo,
            "ranks": ranks,
            "device": device,
            "sample_count": len(rows),
            "verification_pass_count": pass_count,
            "verification_fail_count": fail_count,
            "wall_time_s": _compute_stats(walls),
            "peak_step_time_s": _compute_stats(peaks),
            "migration_count": _compute_stats(migs),
            "bytes_moved": _compute_stats(moved),
        })
    return grouped


def _build_pairwise_comparisons(grouped: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_bucket: Dict[Tuple[str, str, int, str], List[Dict[str, Any]]] = {}
    for g in grouped:
        bucket = (g["workload"], g["algo"], g["ranks"], g["device"])
        by_bucket.setdefault(bucket, []).append(g)

    pairs: List[Dict[str, Any]] = []
    for bucket in sorted(by_bucket.keys()):
        workload, algo, ranks, device = bucket
        entries = by_bucket[bucket]
        adaptive_entries = [e for e in entries if e["policy"] == "adaptive"]
        baseline_entries = [e for e in entries if e["policy"] != "adaptive"]
        for cand in adaptive_entries:
            c_wall = cand["wall_time_s"]["median"]
            c_mig = cand["migration_count"]["median"]
            c_bytes = cand["bytes_moved"]["median"]
            c_peak = cand["peak_step_time_s"]["median"]
            for base in baseline_entries:
                b_wall = base["wall_time_s"]["median"]
                b_mig = base["migration_count"]["median"]
                b_bytes = base["bytes_moved"]["median"]
                b_peak = base["peak_step_time_s"]["median"]
                speedup = (b_wall / c_wall) if (b_wall is not None and c_wall is not None and c_wall > 0.0) else None
                peak_ratio = (b_peak / c_peak) if (b_peak is not None and c_peak is not None and c_peak > 0.0) else None
                mig_delta = int(round(c_mig - b_mig)) if (c_mig is not None and b_mig is not None) else None
                bytes_delta = int(round(c_bytes - b_bytes)) if (c_bytes is not None and b_bytes is not None) else None
                pairs.append({
                    "workload": workload,
                    "algo": algo,
                    "ranks": ranks,
                    "device": device,
                    "baseline_variant": base["variant"],
                    "baseline_ref": base["git_ref"],
                    "baseline_policy": base["policy"],
                    "candidate_variant": cand["variant"],
                    "candidate_ref": cand["git_ref"],
                    "candidate_policy": cand["policy"],
                    "baseline_pass_count": base["verification_pass_count"],
                    "baseline_fail_count": base["verification_fail_count"],
                    "baseline_wall_n": base["wall_time_s"]["count"],
                    "baseline_wall_min_s": base["wall_time_s"]["min"],
                    "baseline_wall_max_s": base["wall_time_s"]["max"],
                    "baseline_median_wall_s": b_wall,
                    "candidate_pass_count": cand["verification_pass_count"],
                    "candidate_fail_count": cand["verification_fail_count"],
                    "candidate_wall_n": cand["wall_time_s"]["count"],
                    "candidate_wall_min_s": cand["wall_time_s"]["min"],
                    "candidate_wall_max_s": cand["wall_time_s"]["max"],
                    "candidate_median_wall_s": c_wall,
                    "speedup_vs_baseline": round(speedup, 6) if speedup is not None else None,
                    "peak_step_ratio_vs_baseline": round(peak_ratio, 6) if peak_ratio is not None else None,
                    "migration_delta": mig_delta,
                    "bytes_moved_delta": bytes_delta,
                })
    return pairs


def aggregate_comparative_results(runs_dir: Any) -> Dict[str, Any]:
    """Aggregate timed Unprofiled Repetitions in runs_dir into CSV and JSON summaries."""
    runs_path = Path(runs_dir)
    manifest_path = runs_path / MANIFEST_JSON_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    records: List[Dict[str, Any]] = []
    warmup_count = 0
    for sample in manifest.get("samples") or []:
        if not sample.get("timed", False) or sample.get("phase") == "warmup":
            warmup_count += 1
            continue
        arts = sample.get("artifacts") or {}
        meta_path = Path(arts["meta_json"]) if arts.get("meta_json") else None
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if (meta_path and meta_path.is_file()) else {}
        exit_code = _safe_int(meta.get("exit_code"))
        log_path = Path(arts["log"]) if arts.get("log") else None
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if (log_path and log_path.is_file()) else ""

        exec_data = (
            parse_execution_report(Path(arts["execution_report"]))
            if arts.get("execution_report")
            else {}
        )
        rep_data = parse_report_csv(Path(arts["report_csv"])) if arts.get("report_csv") else {}
        step_data = parse_benchmark_step_csv(Path(arts["output_csv"])) if arts.get("output_csv") else {}

        wall_time_s = exec_data.get("wall_time_s")
        if wall_time_s is None:
            wall_time_s = rep_data.get("wall_time_s")
        if wall_time_s is None:
            wall_time_s = _safe_float(meta.get("elapsed_s"))

        migration_count = exec_data.get("migration_count")
        if migration_count is None:
            migration_count = rep_data.get("migration_count")

        bytes_moved = exec_data.get("bytes_moved")
        if bytes_moved is None:
            bytes_moved = rep_data.get("bytes_moved")

        migration_time_s = exec_data.get("migration_time_s")
        if migration_time_s is None:
            migration_time_s = rep_data.get("migration_time_s")

        peak_step_time_s = step_data.get("peak_step_time_s")
        if peak_step_time_s is None:
            peak_step_time_s = exec_data.get("peak_step_time_s")
        if peak_step_time_s is None:
            peak_step_time_s = rep_data.get("peak_step_time_s")

        ver_status, ver_detail = _extract_verification(
            exit_code,
            log_text,
            exec_data.get("application_results") or {},
        )

        records.append({
            "sample_id": sample["sample_id"],
            "workload": sample["workload"],
            "variant": sample["variant"],
            "git_ref": sample["git_ref"],
            "policy": sample["policy"],
            "algo": sample["algo"],
            "ranks": sample["ranks"],
            "device": sample["device"],
            "order_mode": sample["order_mode"],
            "repetition": sample["repetition"],
            "aba_slot": sample.get("aba_slot", ""),
            "seed": sample["seed"],
            "run_index": sample["run_index"],
            "wall_time_s": wall_time_s,
            "migration_count": migration_count,
            "bytes_moved": bytes_moved,
            "peak_step_time_s": peak_step_time_s,
            "migration_time_s": migration_time_s,
            "verification_status": ver_status,
            "verification_detail": ver_detail,
            "exit_code": exit_code,
        })

    grouped = _build_grouped_summary(records)
    pairwise = _build_pairwise_comparisons(grouped)

    summary_csv_path = runs_path / SUMMARY_CSV_NAME
    summary_json_path = runs_path / SUMMARY_JSON_NAME
    runs_path.mkdir(parents=True, exist_ok=True)
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            row = {col: ("" if rec[col] is None else rec[col]) for col in SUMMARY_CSV_COLUMNS}
            writer.writerow(row)

    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "environment_boundary": ADR_0002_BOUNDARY_NOTE,
        "runs_dir": str(runs_path),
        "config": manifest.get("config") or {},
        "warmup_samples_excluded": warmup_count,
        "timed_sample_count": len(records),
        "summary_csv": str(summary_csv_path),
        "summary_json": str(summary_json_path),
        "samples": records,
        "grouped_summary": grouped,
        "pairwise_comparisons": pairwise,
    }
    summary_json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def find_latest_comparative_dir(runs_root: Any) -> Optional[Path]:
    """Return the latest colab_compare_* directory under runs_root, or None if absent."""
    if not runs_root:
        return None
    root = Path(runs_root)
    if not root.is_dir():
        return None
    candidates = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith("colab_compare_")),
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def summarize_comparative_results(runs_dir: Any) -> Dict[str, Any]:
    """Read-only summary loader for notebook visualization cells; safe when artifacts are absent."""
    if not runs_dir:
        return {
            "available": False,
            "environment_boundary": ADR_0002_BOUNDARY_NOTE,
            "runs_dir": "",
            "samples": [],
            "grouped_summary": [],
            "pairwise_comparisons": [],
        }
    runs_path = Path(runs_dir)
    json_path = runs_path / SUMMARY_JSON_NAME
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        data["available"] = True
        data.setdefault("environment_boundary", ADR_0002_BOUNDARY_NOTE)
        return data
    if (runs_path / MANIFEST_JSON_NAME).is_file():
        data = aggregate_comparative_results(runs_path)
        data["available"] = True
        return data
    return {
        "available": False,
        "environment_boundary": ADR_0002_BOUNDARY_NOTE,
        "runs_dir": str(runs_path),
        "samples": [],
        "grouped_summary": [],
        "pairwise_comparisons": [],
    }


def _cmd_aggregate(args: argparse.Namespace) -> int:
    summary = aggregate_comparative_results(args.runs_dir)
    print(
        f"Aggregated {summary['timed_sample_count']} timed Unprofiled Repetition(s) "
        f"(excluded {summary['warmup_samples_excluded']} warm-up(s)) -> "
        f"{summary['summary_csv']}, {summary['summary_json']}"
    )
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    manifest = build_comparative_manifest(
        runs_dir=args.runs_dir,
        workloads=_split_csv_arg(args.workloads),
        policies=_split_csv_arg(args.policies),
        ranks=[int(r) for r in _split_csv_arg(args.ranks)],
        device=args.device,
        algos=_split_csv_arg(args.algos),
        order=args.order,
        repetitions=args.repetitions,
        scale=args.scale,
        base_seed=args.seed,
        bin_dir=args.bin_dir or None,
        examples_dir=args.examples_dir or None,
        launcher=args.launcher,
        stats_interval=args.stats_interval,
        stencil_impl=args.stencil_impl,
        profiling_file=args.profiling_file or None,
        baseline_ref=args.baseline_ref or None,
        candidate_ref=args.candidate_ref,
        baseline_bin_dir=args.baseline_bin_dir or None,
        baseline_examples_dir=args.baseline_examples_dir or None,
        baseline_policies=_split_csv_arg(args.baseline_policies) if args.baseline_policies else None,
        candidate_policies=_split_csv_arg(args.candidate_policies) if args.candidate_policies else None,
        iterations_override=args.iterations,
        interval_override=args.interval,
        warmup_iters_override=args.warmup_iters,
        n_override=args.n,
    )
    out_path = Path(args.output) if args.output else Path(args.runs_dir) / MANIFEST_JSON_NAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Schedule generator and summary aggregator for comparative Colab Pre-Cluster Validation."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_p = sub.add_parser("plan", help="Generate comparative_manifest.json.")
    plan_p.add_argument("--runs-dir", required=True)
    plan_p.add_argument("--output", default="")
    plan_p.add_argument("--workloads", default=",".join(ALL_WORKLOADS))
    plan_p.add_argument("--policies", default=",".join(ALL_POLICIES))
    plan_p.add_argument("--ranks", default="1,2")
    plan_p.add_argument("--device", default="all")
    plan_p.add_argument("--algos", default="erad")
    plan_p.add_argument("--order", default="rotated", choices=VALID_ORDERS)
    plan_p.add_argument("--repetitions", type=int, default=3)
    plan_p.add_argument("--scale", default="small", choices=VALID_SCALES)
    plan_p.add_argument("--seed", type=int, default=42)
    plan_p.add_argument("--bin-dir", default="")
    plan_p.add_argument("--examples-dir", default="")
    plan_p.add_argument("--launcher", default="mpirun")
    plan_p.add_argument("--stats-interval", type=int, default=10)
    plan_p.add_argument("--stencil-impl", default="both", choices=VALID_STENCIL_IMPLS)
    plan_p.add_argument("--profiling-file", default="")
    plan_p.add_argument("--baseline-ref", default="")
    plan_p.add_argument("--candidate-ref", default="HEAD")
    plan_p.add_argument("--baseline-bin-dir", default="")
    plan_p.add_argument("--baseline-examples-dir", default="")
    plan_p.add_argument("--baseline-policies", default="")
    plan_p.add_argument("--candidate-policies", default="")
    plan_p.add_argument("--iterations", type=int, default=None)
    plan_p.add_argument("--interval", type=int, default=None)
    plan_p.add_argument("--warmup-iters", type=int, default=None)
    plan_p.add_argument("--n", type=int, default=None)
    plan_p.set_defaults(func=_cmd_plan)

    agg_p = sub.add_parser("aggregate", help="Aggregate sample artifacts into comparative_summary.{csv,json}.")
    agg_p.add_argument("--runs-dir", required=True)
    agg_p.set_defaults(func=_cmd_aggregate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
