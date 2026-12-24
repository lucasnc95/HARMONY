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
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

COLAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = COLAB_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

from metrics_extract import classify_verification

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
SAMPLES_CSV_NAME = "comparative_samples.csv"
MANIFEST_JSON_NAME = "comparative_manifest.json"
PROJECTIONS_NAME = "network_projections.csv"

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
VALID_SCALES: Tuple[str, ...] = ("small", "medium", "large", "paper")
VALID_PRECISIONS: Tuple[str, ...] = ("float", "double")
VALID_HALO_SYNCS: Tuple[str, ...] = ("overlap", "local", "global")
VALID_ALGOS: Tuple[str, ...] = ("erad", "hwtopolb")
VALID_STENCIL_IMPLS: Tuple[str, ...] = ("harmony", "both")

# ---------------------------------------------------------------------------
# Comparative runner constants (Issue #40).
# ---------------------------------------------------------------------------
HEURISTIC_MIN_REPS = 5
DEFAULT_MODE = "full"
SMOKE_MODE = "smoke"
FULL_MODE = "full"

OFFICIAL_BASELINE_POLICY = "dynamic_threshold"
OPTIONAL_BASELINE_POLICY = "off"

# Default smoke preset (tiny, fast, stats-limited since n=2 < HEURISTIC_MIN_REPS).
SMOKE_WORKLOADS: Tuple[str, ...] = ("kneighbor", "ocean")
SMOKE_CANDIDATE_POLICIES: Tuple[str, ...] = ("off", "dynamic_threshold", "adaptive")
SMOKE_BASELINE_POLICIES: Tuple[str, ...] = ("dynamic_threshold",)
SMOKE_REPETITIONS = 2
SMOKE_SCALE = "small"

# Full-mode defaults.
FULL_REPETITIONS = 5
FULL_SCALE = "small"

# Node model (Mode A): 1 virtual node = 1 MPI rank; single shared L4.
NODE_MODEL_VIRTUAL_NODE = "1 MPI rank"
NODE_MODEL_GPU_MODE = "shared_L4_contention"
NODE_MODEL_MPS = "detected_recorded_only"

FEEDBACK_BIAS_NOTE = (
    "In Mode A, adaptive/dynamic_threshold made migration decisions reacting to "
    "real loopback/L4 contention, not to the simulated network profile. Network "
    "projections are conditional sensitivity given observed decisions, not "
    "counterfactual balancer behavior. No unmeasured causal attribution."
)

NETWORK_PROFILES_DEFAULT_NAME = "cluster_profiles.json"

# Mandatory Pre-Cluster Validation boundary note (carried in every artifact).
BOUNDARY_NOTE = (
    "Pre-Cluster Validation runs on a single-node virtualized Colab GPU with "
    "oversubscribed MPI ranks (shared L4, no MIG isolation). Results validate "
    "functional correctness, stability, and relative behavior only; they cannot "
    "substitute multi-node PBS cluster evaluations or support cluster "
    "scalability/speedup claims. Mode A modeled projections are conditional "
    "sensitivity, not absolute cluster prediction."
)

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
    "paper": {
        # Cluster PBS parity preset matching scripts/pbs/paper_cases.sh,
        # scripts/pbs/paper_run.sh, and scripts/pbs/adaptive_n*.pbs (double).
        "his": {
            "x": 128, "y": 128, "z": 1280, "iterations": 10000, "interval": 1000,
            "warmup": 10, "threshold": 0.01, "precision": "double",
            "gather_final": 0, "cpu_host_cores": 1, "halo_sync": "overlap",
        },
        "ocean": {
            "nx": 8192, "ny": 20480, "iterations": 10000, "interval": 1000,
            "warmup": 10, "threshold": 0.01, "precision": "double",
            "gather_final": 0, "stencil_impl": "harmony",
            "cpu_host_cores": 1, "halo_sync": "overlap",
        },
        "lu": {
            "nx": 8192, "ny": 20480, "iterations": 1000, "interval": 100,
            "warmup": 10, "flop_repeat": 16, "chains": 4, "threshold": 0.01,
            "precision": "double", "gather_final": 0, "stencil_impl": "harmony",
            "cpu_host_cores": 1, "halo_sync": "overlap",
        },
        "map": {
            "n": 167772160, "iterations": 1000, "interval": 100,
            "warmup": 10, "flop_repeat": 16, "chains": 4, "threshold": 0.01,
            "precision": "double", "gather_final": 0, "stencil_impl": "harmony",
            "cpu_host_cores": 1, "halo_sync": "overlap",
        },
        "cardiac": {
            "nx": 128, "ny": 128, "nz": 384, "dx": 0.02, "dt": 0.05,
            "time": 5.0, "interval": 10, "warmup": 10, "threshold": 0.01,
            "check": 0, "precision": "double",
            "cpu_host_cores": 1, "halo_sync": "overlap",
        },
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


# ---------------------------------------------------------------------------
# Rank detection (Issue #40): dynamic from visible vCPUs/slots.
# ---------------------------------------------------------------------------
def detect_visible_slots() -> int:
    """Return the number of visible CPU slots/vCPUs for this session.

    Hermetic: injectable via the HARMONY_VISIBLE_SLOTS environment variable;
    otherwise falls back to os.cpu_count().
    """
    env_val = os.environ.get("HARMONY_VISIBLE_SLOTS")
    if env_val is not None and env_val.strip():
        try:
            return max(0, int(env_val.strip()))
        except ValueError:
            pass
    try:
        return int(os.cpu_count() or 0)
    except (TypeError, NotImplementedError):
        return 0


def detect_default_ranks(visible_slots: Optional[int] = None) -> List[int]:
    """Default rank set per the Issue #40 rank rule.

    Always includes ``1`` (policy-overhead check, non-balancing) and ``2``
    (small/degenerate). Includes ``4`` when it fits without oversubscription
    (visible_slots >= 4). No other ranks are hardcoded.
    """
    if visible_slots is None:
        visible_slots = detect_visible_slots()
    ranks = [1, 2]
    if visible_slots >= 4:
        ranks.append(4)
    return ranks


def rank_oversubscribed(rank: int, visible_slots: Optional[int] = None) -> bool:
    """True when ``rank`` exceeds visible slots (oversubscribed execution)."""
    if visible_slots is None:
        visible_slots = detect_visible_slots()
    return visible_slots > 0 and rank > visible_slots


# ---------------------------------------------------------------------------
# Ref / binary traceability helpers.
# ---------------------------------------------------------------------------
def _git_rev_parse(ref: str) -> Optional[str]:
    """Return the commit SHA for ``ref`` (None when git is unavailable/ref bad)."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
            capture_output=True, text=True, check=False, timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        pass
    return None


def _sha256_file(path: str) -> Optional[str]:
    """Return the SHA-256 hex digest of a file (None when unreadable/missing)."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _side_binary_hashes(
    workloads: Sequence[str],
    bin_dir: Optional[str],
    examples_dir: Optional[str],
) -> Dict[str, Optional[str]]:
    """SHA-256 hash per workload for the binaries available on one ref side."""
    hashes: Dict[str, Optional[str]] = {}
    for workload in workloads:
        binary, _kind = _resolve_binary(workload, bin_dir or "", examples_dir or "")
        hashes[workload] = _sha256_file(binary)
    return hashes


def _new_run_id() -> str:
    """Generate a stable, unique run identifier."""
    return f"run-{int(time.time())}-{uuid.uuid4().hex[:8]}"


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
    precision: Optional[str] = None,
    cpu_host_cores: Optional[int] = None,
    halo_sync: Optional[str] = None,
    gather_final: Optional[int] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Build MPI command line and expected artifact paths for one sample."""
    spec = dict(SCALE_PRESETS[scale][workload])
    eff_precision = precision if precision else spec.get("precision")
    eff_cpu_host_cores = cpu_host_cores if cpu_host_cores is not None else spec.get("cpu_host_cores")
    eff_halo_sync = halo_sync if halo_sync else spec.get("halo_sync")
    eff_gather = gather_final if gather_final is not None else spec.get("gather_final")
    eff_stencil_impl = "harmony" if eff_gather == 0 else stencil_impl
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
            if eff_gather is not None:
                cmd.extend(["--gather-final", str(eff_gather)])
        elif workload in ("ocean", "lu", "map"):
            cmd.extend([
                "--impl", eff_stencil_impl,
                "--kernel", workload,
                "--iters", str(iters),
                "--rebalance-interval", str(interval),
                "--balance-warmup", str(warmup_probe),
                "--rebalance-threshold", str(spec["threshold"]),
            ])
            if eff_gather is not None:
                cmd.extend(["--gather", str(eff_gather)])
            if workload == "map":
                n_val = n_override if n_override is not None else spec["n"]
                cmd.extend(["--n", str(n_val), "--flop-repeat", str(spec["flop_repeat"])])
                if "chains" in spec:
                    cmd.extend(["--chains", str(spec["chains"])])
            else:
                cmd.extend(["--nx", str(spec["nx"]), "--ny", str(spec["ny"])])
                if workload == "lu":
                    cmd.extend(["--flop-repeat", str(spec["flop_repeat"]), "--chains", str(spec["chains"])])
        elif workload == "cardiac":
            cardiac_time = float(spec["time"])
            cardiac_check = "0" if (is_warmup or spec.get("check", 1) == 0) else "1"
            cmd.extend([
                "--nx", str(spec["nx"]),
                "--ny", str(spec["ny"]),
                "--nz", str(spec["nz"]),
                "--time", str(cardiac_time),
                "--rebalance-interval", str(interval),
                "--balance-warmup", str(warmup_probe),
                "--rebalance-threshold", str(spec["threshold"]),
                "--check", cardiac_check,
            ])
            if "dx" in spec:
                cmd.extend(["--dx", str(spec["dx"])])
            if "dt" in spec:
                cmd.extend(["--dt", str(spec["dt"])])

        if eff_precision:
            cmd.extend(["--precision", str(eff_precision)])
        cmd.extend(POLICY_TO_EXAMPLE_ARGS[policy])
        cmd.extend(["--device", device])
        if eff_cpu_host_cores is not None:
            cmd.extend(["--cpu-host-cores", str(eff_cpu_host_cores)])
        if eff_halo_sync:
            cmd.extend(["--halo-sync", str(eff_halo_sync)])
        if stats_interval > 0:
            cmd.extend(["--stats-interval", str(stats_interval)])
        cmd.extend([
            "--report-csv", report_csv,
            "--execution-report", execution_report,
        ])
        if profiling_file and (policy.endswith("_profiled") or policy == "adaptive"):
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
        if profiling_file and (policy.endswith("_profiled") or policy == "adaptive"):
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

    b_pols = list(baseline_policies) if baseline_policies is not None else [OFFICIAL_BASELINE_POLICY]
    c_pols = list(candidate_policies) if candidate_policies is not None else list(policies)
    arms: List[Tuple[str, str, str]] = []
    for p in b_pols:
        arms.append(("baseline", baseline_ref, p))
    for p in c_pols:
        arms.append(("candidate", candidate_ref, p))
    if not arms:
        raise ValueError("No arms generated for baseline-vs-candidate comparison")
    return arms


class OrderedArm(NamedTuple):
    variant: str
    git_ref: str
    policy: str
    aba_slot: str
    pair_name: str


def _order_arms_for_repetition(
    arms: Sequence[Tuple[str, str, str]],
    order: str,
    repetition: int,
) -> List[OrderedArm]:
    """Return ordered arms for one repetition without dropping arms in A/B/A mode."""
    if order == "rotated":
        shift = repetition % len(arms)
        rotated = list(arms[shift:]) + list(arms[:shift])
        return [OrderedArm(v, g, p, "", "") for v, g, p in rotated]

    # Policy A/B/A Test ordering (distinct from GLOSSARY ERAD -> HWTOPOLB -> ERAD A/B/A):
    # pair each baseline arm (A) with each target adaptive arm (B) as A1 -> B -> A2.
    # If no adaptive arm is present, pair the first arm with each remaining arm as A1 -> B -> A2.
    adaptive_arms = [a for a in arms if a[2] == "adaptive"]
    baseline_arms = [a for a in arms if a[2] != "adaptive"]
    if adaptive_arms and baseline_arms:
        ordered: List[OrderedArm] = []
        multi_adaptive = len(adaptive_arms) > 1
        for a_arm in baseline_arms:
            same_policy_count = sum(1 for x in baseline_arms if x[2] == a_arm[2])
            a_label = f"{a_arm[0]}_{a_arm[2]}" if same_policy_count > 1 else a_arm[2]
            for b_arm in adaptive_arms:
                pair_name = f"{a_label}_vs_{b_arm[0]}" if multi_adaptive else a_label
                ordered.append(OrderedArm(a_arm[0], a_arm[1], a_arm[2], "A1", pair_name))
                ordered.append(OrderedArm(b_arm[0], b_arm[1], b_arm[2], "B", pair_name))
                ordered.append(OrderedArm(a_arm[0], a_arm[1], a_arm[2], "A2", pair_name))
        return ordered
    if len(arms) >= 2:
        ordered = []
        a_arm = arms[0]
        multi_target = len(arms) > 2
        for b_arm in arms[1:]:
            pair_name = f"{a_arm[2]}_vs_{b_arm[0]}_{b_arm[2]}" if multi_target else a_arm[2]
            ordered.append(OrderedArm(a_arm[0], a_arm[1], a_arm[2], "A1", pair_name))
            ordered.append(OrderedArm(b_arm[0], b_arm[1], b_arm[2], "B", pair_name))
            ordered.append(OrderedArm(a_arm[0], a_arm[1], a_arm[2], "A2", pair_name))
        return ordered
    a_arm = arms[0]
    return [OrderedArm(a_arm[0], a_arm[1], a_arm[2], "A1", a_arm[2])]


def build_comparative_manifest(
    *,
    runs_dir: str,
    workloads: Optional[Sequence[str]] = None,
    policies: Optional[Sequence[str]] = None,
    ranks: Optional[Sequence[int]] = None,
    device: str = "all",
    algos: Sequence[str] = ("erad",),
    order: str = "rotated",
    repetitions: Optional[int] = None,
    scale: Optional[str] = None,
    base_seed: int = 42,
    bin_dir: Optional[str] = None,
    examples_dir: Optional[str] = None,
    launcher: str = "mpirun",
    stats_interval: int = 10,
    stencil_impl: str = "both",
    profiling_file: Optional[str] = None,
    baseline_ref: Optional[str] = None,
    candidate_ref: str = "HEAD",
    current_ref: Optional[str] = None,
    baseline_bin_dir: Optional[str] = None,
    baseline_examples_dir: Optional[str] = None,
    baseline_policies: Optional[Sequence[str]] = None,
    candidate_policies: Optional[Sequence[str]] = None,
    full_matrix_both_refs: bool = False,
    iterations_override: Optional[int] = None,
    interval_override: Optional[int] = None,
    warmup_iters_override: Optional[int] = None,
    n_override: Optional[int] = None,
    precision: Optional[str] = None,
    cpu_host_cores: Optional[int] = None,
    halo_sync: Optional[str] = None,
    gather_final: Optional[int] = None,
    # Issue #40 additions.
    mode: str = DEFAULT_MODE,
    resume: bool = False,
    allow_cross_session: bool = False,
    allow_warn: bool = False,
    session_profile_path: Optional[str] = None,
    session_verdict: Optional[str] = None,
    session_compatible: Optional[bool] = None,
    telemetry_enabled: bool = True,
    telemetry_source: str = "nvidia-smi",
    telemetry_interval_s: int = 1,
    telemetry_throttle_field: Optional[str] = None,
    telemetry_artifact_path: Optional[str] = None,
    network_profiles_ref: Optional[str] = None,
    visible_slots: Optional[int] = None,
    missing_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate the complete comparative Pre-Cluster Validation execution manifest.

    Issue #40 additions: --mode smoke/full selection, dynamic rank detection with
    per-run oversubscribed marking, A/B ref traceability (ref/commit SHA/worktree
    path/binary hash per side), session verdict/resume gate fields, telemetry
    metadata, network-profiles ref, feedback-bias and boundary notes, and
    missing_metrics.
    """
    # --- Mode presets (applied when a parameter is left at its None default). ---
    if mode not in (SMOKE_MODE, FULL_MODE):
        raise ValueError(f"Unknown mode '{mode}' (expected one of: {', '.join((SMOKE_MODE, FULL_MODE))})")
    if workloads is None:
        workloads = SMOKE_WORKLOADS if mode == SMOKE_MODE else ALL_WORKLOADS
    if policies is None:
        policies = SMOKE_CANDIDATE_POLICIES if mode == SMOKE_MODE else ALL_POLICIES
    if ranks is None:
        ranks = detect_default_ranks(visible_slots)
    if repetitions is None:
        repetitions = SMOKE_REPETITIONS if mode == SMOKE_MODE else FULL_REPETITIONS
    if scale is None:
        scale = SMOKE_SCALE if mode == SMOKE_MODE else FULL_SCALE
    if candidate_policies is None:
        candidate_policies = list(policies)
    # Default baseline: official baseline only (+ optional off when requested).
    if baseline_policies is None:
        if full_matrix_both_refs:
            baseline_policies = list(policies)
        elif mode == SMOKE_MODE:
            baseline_policies = list(SMOKE_BASELINE_POLICIES)
        else:
            baseline_policies = [OFFICIAL_BASELINE_POLICY]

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
    if precision is not None and precision not in VALID_PRECISIONS:
        raise ValueError(f"Unknown precision '{precision}' (expected one of: {', '.join(VALID_PRECISIONS)})")
    if halo_sync is not None and halo_sync not in VALID_HALO_SYNCS:
        raise ValueError(f"Unknown halo_sync '{halo_sync}' (expected one of: {', '.join(VALID_HALO_SYNCS)})")
    if gather_final is not None and gather_final not in (0, 1):
        raise ValueError("gather_final must be 0 or 1")
    if cpu_host_cores is not None and cpu_host_cores < 0:
        raise ValueError("cpu_host_cores must be >= 0")
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    vs = visible_slots if visible_slots is not None else detect_visible_slots()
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

    # Ref traceability: commit SHA + binary hash per side.
    candidate_commit = _git_rev_parse(candidate_ref) if candidate_ref else None
    baseline_commit = _git_rev_parse(baseline_ref) if baseline_ref else None
    candidate_worktree = ""  # candidate runs from the current checkout.
    baseline_worktree = resolved_base_bin.rsplit("/bin", 1)[0] if baseline_ref else ""
    candidate_hashes = _side_binary_hashes(w_list, resolved_bin, resolved_examples)
    baseline_hashes = _side_binary_hashes(w_list, resolved_base_bin, resolved_base_examples)

    refs: Dict[str, Any] = {
        "candidate": {
            "ref": candidate_ref,
            "commit_sha": candidate_commit,
            "worktree_path": candidate_worktree,
            "binary_hash": candidate_hashes,
            "policies": list(c_pols) if c_pols is not None else list(p_list),
        },
        "baseline": {
            "ref": baseline_ref,
            "commit_sha": baseline_commit,
            "worktree_path": baseline_worktree,
            "binary_hash": baseline_hashes,
            "policies": list(b_pols) if b_pols is not None else [OFFICIAL_BASELINE_POLICY],
        },
        "official_baseline_policy": OFFICIAL_BASELINE_POLICY,
        "sides": ["candidate"] + (["baseline"] if baseline_ref else []),
    }
    if current_ref is not None:
        refs["current_ref"] = current_ref

    runs_path = Path(runs_dir)
    samples: List[Dict[str, Any]] = []
    run_index = 0

    for workload in w_list:
        is_bench = workload in ("kneighbor", "leanmd")
        wl_algos = a_list if is_bench else ["default"]
        for np_val in r_list:
            oversubscribed = rank_oversubscribed(np_val, vs)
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
                    precision=precision,
                    cpu_host_cores=cpu_host_cores,
                    halo_sync=halo_sync,
                    gather_final=gather_final,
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
                    "oversubscribed": oversubscribed,
                    "visible_slots": vs,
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
                    for slot_idx, item in enumerate(seq):
                        variant, git_ref, policy, aba_slot, pair_name = item
                        v_bin_dir = resolved_base_bin if variant == "baseline" else resolved_bin
                        v_ex_dir = resolved_base_examples if variant == "baseline" else resolved_examples
                        binary, kind = _resolve_binary(workload, v_bin_dir, v_ex_dir)
                        if aba_slot:
                            suffix = f"_{pair_name}_{aba_slot}" if pair_name else f"_{aba_slot}"
                        else:
                            suffix = f"_s{slot_idx}"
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
                            precision=precision,
                            cpu_host_cores=cpu_host_cores,
                            halo_sync=halo_sync,
                            gather_final=gather_final,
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
                            "oversubscribed": oversubscribed,
                            "visible_slots": vs,
                            "binary": binary,
                            "command": cmd,
                            "sample_dir": str(s_dir),
                            "artifacts": artifacts,
                        })
                        run_index += 1

    # Uniqueness validation during planning to prevent duplicate sample_ids or output dirs.
    seen_sample_ids = set()
    seen_sample_dirs = set()
    for s in samples:
        sid = s["sample_id"]
        if sid in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id detected in planned execution specs: {sid}")
        seen_sample_ids.add(sid)
        sdir = s["sample_dir"]
        if sdir in seen_sample_dirs:
            raise ValueError(f"Duplicate sample_dir detected in planned execution specs: {sdir}")
        seen_sample_dirs.add(sdir)

    # Session / resume gate fields.
    session = {
        "verdict": session_verdict,
        "profile_path": session_profile_path,
        "compatible_for_relative_compare": session_compatible,
        "allow_warn": bool(allow_warn),
        "allow_cross_session": bool(allow_cross_session),
    }
    gate_overrides = {
        "allow_warn": bool(allow_warn),
        "allow_cross_session": bool(allow_cross_session),
    }

    # Telemetry metadata block.
    telemetry = {
        "enabled": bool(telemetry_enabled),
        "source": telemetry_source,
        "interval_s": int(telemetry_interval_s),
        "throttle_field": telemetry_throttle_field,
        "throttle_fields_probed": ["clocks_event_reasons.active", "clocks_throttle_reasons.active"],
        "artifact_path": telemetry_artifact_path,
        "note": "Single continuous collector; no per-sample nvidia-smi spawning.",
    }

    if network_profiles_ref is None:
        network_profiles_ref = str(COLAB_DIR / NETWORK_PROFILES_DEFAULT_NAME)

    missing = missing_metrics if missing_metrics is not None else {
        "by_sample": {},
        "by_workload": {w: [] for w in w_list},
        "note": "Populated after metrics normalization (metrics_extract normalize).",
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": _new_run_id(),
        "mode": mode,
        "environment_boundary": ADR_0002_BOUNDARY_NOTE,
        "boundary_note": BOUNDARY_NOTE,
        "runs_dir": str(runs_path),
        "session": session,
        "refs": refs,
        "matrix": {
            "workloads": w_list,
            "policies": p_list,
            "candidate_policies": list(c_pols) if c_pols is not None else list(p_list),
            "baseline_policies": list(b_pols) if b_pols is not None else [OFFICIAL_BASELINE_POLICY],
            "ranks": r_list,
            "visible_slots": vs,
            "oversubscribed_by_rank": {int(r): rank_oversubscribed(int(r), vs) for r in r_list},
            "device": device,
            "algos": a_list,
            "order": order,
            "repetitions": repetitions,
            "scale": scale,
            "base_seed": base_seed,
            "full_matrix_both_refs": bool(full_matrix_both_refs),
        },
        "node_model": {
            "virtual_node": NODE_MODEL_VIRTUAL_NODE,
            "gpu_mode": NODE_MODEL_GPU_MODE,
            "mps": NODE_MODEL_MPS,
            "ranks_detected": r_list,
            "visible_slots": vs,
            "boundary_note": BOUNDARY_NOTE,
        },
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
            "precision": precision or "",
            "cpu_host_cores": cpu_host_cores,
            "halo_sync": halo_sync or "",
            "gather_final": gather_final,
            "profiling_file": profiling_file or "",
            "baseline_ref": baseline_ref or "",
            "candidate_ref": candidate_ref,
            "current_ref": current_ref or "",
            "baseline_bin_dir": resolved_base_bin if baseline_ref else "",
            "baseline_examples_dir": resolved_base_examples if baseline_ref else "",
            "mode": mode,
            "resume": bool(resume),
        },
        "telemetry": telemetry,
        "network_profiles_ref": network_profiles_ref,
        "feedback_bias_note": FEEDBACK_BIAS_NOTE,
        "boundary_note": BOUNDARY_NOTE,
        "missing_metrics": missing,
        "gate_overrides": gate_overrides,
        "summary_artifacts": {
            "manifest_json": str(runs_path / MANIFEST_JSON_NAME),
            "summary_csv": str(runs_path / SUMMARY_CSV_NAME),
            "summary_json": str(runs_path / SUMMARY_JSON_NAME),
            "samples_csv": str(runs_path / "comparative_samples.csv"),
            "telemetry_artifact": telemetry_artifact_path,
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


def _compute_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "median": round(statistics.median(values), 9),
        "min": round(min(values), 9),
        "max": round(max(values), 9),
    }


def _quantile(sorted_values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolation (type 7) quantile of an already-sorted sequence."""
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])
    h = (n - 1) * float(q)
    lo = int(math.floor(h))
    hi = int(math.ceil(h))
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo]))


def _opt_float(value: Any) -> Optional[float]:
    if value is None or value == "" or value == "NA":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_int(value: Any) -> Any:
    f = _opt_float(value)
    if f is None or not f.is_integer():
        return value
    return int(f)


def _is_timed_sample(row: Dict[str, Any]) -> bool:
    return str(row.get("phase", "")).lower() != "warmup" and str(row.get("timed", "")).lower() in ("1", "true", "yes")


def _compute_group_stats(values: Sequence[Any]) -> Dict[str, Any]:
    """Robust dispersion stats for one metric within one group.

    Returns n, median, min, max, mad, iqr, p95 and stats_limited (True when
    n < HEURISTIC_MIN_REPS). When stats_limited, iqr/p95/mad are omitted
    (None) rather than overclaiming on small samples.
    """
    vals = [_opt_float(v) for v in values]
    vals = [v for v in vals if v is not None]
    n = len(vals)
    limited = n < HEURISTIC_MIN_REPS
    if n == 0:
        return {
            "n": 0, "median": None, "min": None, "max": None,
            "mad": None, "iqr": None, "p95": None, "stats_limited": True,
        }
    s = sorted(vals)
    median = _quantile(s, 0.5)
    result: Dict[str, Any] = {
        "n": n,
        "median": round(median, 9),
        "min": round(s[0], 9),
        "max": round(s[-1], 9),
        "mad": None,
        "iqr": None,
        "p95": None,
        "stats_limited": bool(limited),
    }
    if not limited and n >= 2:
        q1 = _quantile(s, 0.25)
        q3 = _quantile(s, 0.75)
        result["iqr"] = round(q3 - q1, 9)
        result["p95"] = round(_quantile(s, 0.95), 9)
        deviations = sorted(abs(v - median) for v in s)
        result["mad"] = round(_quantile(deviations, 0.5), 9)
    return result


def _norm_bool(value: Any) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y", "t")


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

        loop_match = re.search(r"loop_time_s\s*[=:]\s*([0-9.eE+-]+)", log_text)
        loop_time_s = _safe_float(loop_match.group(1)) if loop_match else None

        ver_status, ver_detail = classify_verification(
            exit_code,
            log_text,
            exec_data.get("application_results") or {},
            missing_exit_detail="missing exit metadata",
        )

        records.append({
            "sample_id": sample["sample_id"],
            "workload": sample["workload"],
            "phase": sample.get("phase", "timed"),
            "timed": True,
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
            "oversubscribed": sample.get("oversubscribed"),
            "visible_slots": sample.get("visible_slots"),
            "wall_time_s": wall_time_s,
            "loop_time_s": loop_time_s,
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
    samples_csv_path = runs_path / SAMPLES_CSV_NAME
    runs_path.mkdir(parents=True, exist_ok=True)
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            row = {col: ("" if rec[col] is None else rec[col]) for col in SUMMARY_CSV_COLUMNS}
            writer.writerow(row)

    # comparative_samples.csv: frozen 24-column measured schema (colab/METRICS_SCHEMA.md).
    SAMPLES_CSV_COLUMNS: Tuple[str, ...] = (
        "sample_id", "workload", "phase", "timed", "variant", "git_ref", "policy",
        "algo", "ranks", "device", "order_mode", "repetition", "aba_slot", "seed",
        "run_index", "wall_time_s", "loop_time_s", "peak_step_time_s",
        "migration_count", "bytes_moved", "migration_time_s",
        "verification_status", "verification_detail", "exit_code",
    )
    with samples_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SAMPLES_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            row = {
                col: (
                    "true" if rec[col] is True else
                    "false" if rec[col] is False else
                    ("" if (col == "aba_slot" and rec[col] is None) else
                     ("NA" if rec[col] is None else rec[col]))
                )
                for col in SAMPLES_CSV_COLUMNS
            }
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


_MEASURED_METRICS: Tuple[str, ...] = (
    "wall_time_s",
    "peak_step_time_s",
    "migration_count",
    "bytes_moved",
    "migration_time_s",
)

_PROJECTION_METRICS: Tuple[str, ...] = (
    "t_projected_s",
    "t_hockney_s",
    "t_delta_raw_s",
    "t_comm_modeled_s",
    "t_projected_incremental_s",
)


def _sort_key(key: Tuple[Any, ...]) -> Tuple[str, ...]:
    """Sort key that never raises on mixed int/str group keys."""
    return tuple(str(x) for x in key)


def _group_rows_by_keys(
    rows: Sequence[Dict[str, Any]], key_cols: Sequence[str]
) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(c) for c in key_cols)
        groups.setdefault(key, []).append(row)
    return groups


def build_measured_groups(
    samples: Sequence[Dict[str, Any]],
    official_baseline_policy: str,
    current_ref_side: Optional[str],
) -> List[Dict[str, Any]]:
    """Aggregate measured (measured_real) samples by
    (ref_side, workload, policy, ranks, device) with per-metric stats and
    numeric deltas/ratios vs dynamic_threshold and vs the current ref.

    No winner/better/worse field is ever emitted.
    """
    timed = [r for r in samples if _is_timed_sample(r)]
    normalized: List[Dict[str, Any]] = []
    for r in timed:
        nr = dict(r)
        nr["ranks"] = _opt_int(nr.get("ranks"))
        normalized.append(nr)
    groups = _group_rows_by_keys(normalized, ("variant", "workload", "policy", "ranks", "device"))

    medians: Dict[Tuple[Any, ...], Dict[str, Optional[float]]] = {}
    for key, rows in groups.items():
        medians[key] = {
            m: _compute_group_stats([_opt_float(r.get(m)) for r in rows])["median"]
            for m in _MEASURED_METRICS
        }

    out: List[Dict[str, Any]] = []
    for key in sorted(groups.keys(), key=_sort_key):
        variant, workload, policy, ranks, device = key
        rows = groups[key]
        for metric in _MEASURED_METRICS:
            stats = _compute_group_stats([_opt_float(r.get(metric)) for r in rows])
            median = stats["median"]

            # Delta/ratio vs the official dynamic_threshold baseline on the same side.
            dt_key = (variant, workload, official_baseline_policy, ranks, device)
            dt_med = medians.get(dt_key, {}).get(metric)
            if policy == official_baseline_policy:
                d_dt, r_dt = 0.0, 1.0
            elif dt_med is None or dt_med == 0:
                d_dt, r_dt = None, None
            else:
                d_dt = round(median - dt_med, 9) if median is not None else None
                r_dt = round(median / dt_med, 9) if median is not None else None

            # Delta/ratio vs the current ref side's dynamic_threshold.
            if current_ref_side:
                if variant == current_ref_side and policy == official_baseline_policy:
                    d_cur, r_cur = 0.0, 1.0
                else:
                    cur_key = (current_ref_side, workload, official_baseline_policy, ranks, device)
                    cur_med = medians.get(cur_key, {}).get(metric)
                    if cur_med is None or cur_med == 0:
                        d_cur, r_cur = None, None
                    else:
                        d_cur = round(median - cur_med, 9) if median is not None else None
                        r_cur = round(median / cur_med, 9) if median is not None else None
            else:
                d_cur, r_cur = None, None

            out.append({
                "group_kind": "measured",
                "ref_side": variant,
                "workload": workload,
                "policy": policy,
                "ranks": ranks,
                "device": device,
                "profile_name": "",
                "metric": metric,
                "value_domain": "measured_real",
                **stats,
                "delta_vs_dynamic_threshold": d_dt,
                "ratio_vs_dynamic_threshold": r_dt,
                "delta_vs_current_ref": d_cur,
                "ratio_vs_current_ref": r_cur,
            })
    return out


def build_projection_groups(
    projections: Sequence[Dict[str, Any]],
    current_ref_side: Optional[str],
) -> List[Dict[str, Any]]:
    """Aggregate modeled projections by
    (ref_side, workload, policy, ranks, device, profile_name) with per-metric
    stats plus t_delta_raw_s / clamped_to_zero awareness.

    current_ref_side is accepted for signature symmetry but projections carry
    no verdict vs ref (no winner/better/worse).
    """
    groups = _group_rows_by_keys(
        projections, ("variant", "workload", "policy", "ranks", "device", "profile_name")
    )
    out: List[Dict[str, Any]] = []
    for key in sorted(groups.keys(), key=_sort_key):
        variant, workload, policy, ranks, device, profile_name = key
        rows = groups[key]
        for metric in _PROJECTION_METRICS:
            stats = _compute_group_stats([_opt_float(r.get(metric)) for r in rows])
            t_delta_vals = [_opt_float(r.get("t_delta_raw_s")) for r in rows]
            clamped = [_norm_bool(r.get("clamped_to_zero")) for r in rows]
            clamped_count = sum(1 for c in clamped if c)
            out.append({
                "group_kind": "projection",
                "ref_side": variant,
                "workload": workload,
                "policy": policy,
                "ranks": ranks,
                "device": device,
                "profile_name": profile_name,
                "metric": metric,
                "value_domain": "modeled",
                **stats,
                "t_delta_raw_s_median": _compute_group_stats(t_delta_vals)["median"],
                "clamped_to_zero_count": clamped_count,
                "clamped_to_zero_any": clamped_count > 0,
            })
    return out


def build_comparative_summary(
    runs_dir: Any,
    current_ref_side: Optional[str] = None,
) -> Dict[str, Any]:
    """Build comparative_summary.json/.csv from normalized artifacts.

    Reads comparative_samples.csv (measured_real) and, when present,
    network_projections.csv (modeled), joins projections to samples for
    workload/policy/ranks/device, and aggregates both with median/MAD/IQR/
    p95/min/max/n plus stats_limited (n < HEURISTIC_MIN_REPS). Emits numeric
    deltas/ratios vs dynamic_threshold and vs the current ref. Never emits a
    winner/better/worse field.
    """
    runs_path = Path(runs_dir)
    manifest_path = runs_path / MANIFEST_JSON_NAME
    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    refs = manifest.get("refs", {}) or {}
    official_baseline_policy = refs.get("official_baseline_policy", OFFICIAL_BASELINE_POLICY)
    feedback_bias_note = manifest.get("feedback_bias_note", FEEDBACK_BIAS_NOTE)
    boundary_note = manifest.get("boundary_note", BOUNDARY_NOTE)
    environment_boundary = manifest.get("environment_boundary", ADR_0002_BOUNDARY_NOTE)

    # Measured samples (measured_real).
    samples: List[Dict[str, Any]] = []
    sample_by_id: Dict[str, Dict[str, Any]] = {}
    samples_path = runs_path / SAMPLES_CSV_NAME
    if samples_path.is_file():
        with samples_path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = row.get("sample_id") or ""
                sample_by_id[sid] = row
                samples.append(row)

    measured_groups = build_measured_groups(samples, official_baseline_policy, current_ref_side)

    # Modeled projections (modeled), joined to samples for identity fields.
    projections: List[Dict[str, Any]] = []
    proj_path = runs_path / PROJECTIONS_NAME
    if proj_path.is_file():
        with proj_path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sample = sample_by_id.get(row.get("sample_id"), {})
                joined = dict(row)
                joined["workload"] = sample.get("workload", "NA")
                joined["policy"] = sample.get("policy", "NA")
                joined["device"] = sample.get("device", "NA")
                joined["ranks"] = _opt_int(sample.get("ranks"))
                joined["variant"] = sample.get("variant", row.get("variant", "NA"))
                projections.append(joined)
    projection_groups = build_projection_groups(projections, current_ref_side)

    all_groups = measured_groups + projection_groups

    runs_path.mkdir(parents=True, exist_ok=True)
    summary_json_path = runs_path / SUMMARY_JSON_NAME
    summary_csv_path = runs_path / SUMMARY_CSV_NAME

    csv_columns = [
        "group_kind", "ref_side", "workload", "policy", "ranks", "device",
        "profile_name", "metric", "value_domain",
        "n", "median", "mad", "iqr", "p95", "min", "max", "stats_limited",
        "delta_vs_dynamic_threshold", "ratio_vs_dynamic_threshold",
        "delta_vs_current_ref", "ratio_vs_current_ref",
        "t_delta_raw_s_median", "clamped_to_zero_count", "clamped_to_zero_any",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        for g in all_groups:
            writer.writerow(g)

    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "runs_dir": str(runs_path),
        "environment_boundary": environment_boundary,
        "feedback_bias_note": feedback_bias_note,
        "boundary_note": boundary_note,
        "official_baseline_policy": official_baseline_policy,
        "current_ref_side": current_ref_side,
        "measured_groups": measured_groups,
        "projection_groups": projection_groups,
        "group_count": len(all_groups),
        "measured_sample_count": len(samples),
        "projection_sample_count": len(projections),
        "summary_csv": str(summary_csv_path),
        "summary_json": str(summary_json_path),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _cmd_aggregate(args: argparse.Namespace) -> int:
    summary = aggregate_comparative_results(args.runs_dir)
    print(
        f"Aggregated {summary['timed_sample_count']} timed Unprofiled Repetition(s) "
        f"(excluded {summary['warmup_samples_excluded']} warm-up(s)) -> "
        f"{summary['summary_csv']}, {summary['summary_json']}"
    )
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    summary = build_comparative_summary(args.runs_dir, current_ref_side=args.current_ref_side)
    print(
        f"Built comparative summary: {summary['group_count']} group(s) "
        f"({summary['measured_sample_count']} measured sample(s), "
        f"{summary['projection_sample_count']} projection row(s)) -> "
        f"{summary['summary_csv']}, {summary['summary_json']}"
    )
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    manifest = build_comparative_manifest(
        runs_dir=args.runs_dir,
        workloads=_split_csv_arg(args.workloads) or None,
        policies=_split_csv_arg(args.policies) or None,
        ranks=([int(r) for r in _split_csv_arg(args.ranks)] or None),
        device=args.device,
        algos=_split_csv_arg(args.algos),
        order=args.order,
        repetitions=(args.repetitions or None),
        scale=(args.scale or None),
        base_seed=args.seed,
        bin_dir=args.bin_dir or None,
        examples_dir=args.examples_dir or None,
        launcher=args.launcher,
        stats_interval=args.stats_interval,
        stencil_impl=args.stencil_impl,
        profiling_file=args.profiling_file or None,
        baseline_ref=args.baseline_ref or None,
        candidate_ref=args.candidate_ref,
        current_ref=args.current_ref or None,
        baseline_bin_dir=args.baseline_bin_dir or None,
        baseline_examples_dir=args.baseline_examples_dir or None,
        baseline_policies=_split_csv_arg(args.baseline_policies) if args.baseline_policies else None,
        candidate_policies=_split_csv_arg(args.candidate_policies) if args.candidate_policies else None,
        full_matrix_both_refs=args.full_matrix_both_refs,
        iterations_override=args.iterations,
        interval_override=args.interval,
        warmup_iters_override=args.warmup_iters,
        n_override=args.n,
        precision=args.precision or None,
        cpu_host_cores=args.cpu_host_cores,
        halo_sync=args.halo_sync or None,
        gather_final=args.gather_final,
        mode=args.mode,
        resume=args.resume,
        allow_cross_session=args.allow_cross_session,
        allow_warn=args.allow_warn,
        session_profile_path=args.session_profile or None,
        session_verdict=args.session_verdict or None,
        session_compatible=(_to_bool(args.session_compatible) if args.session_compatible else None),
        telemetry_enabled=args.telemetry,
        telemetry_source=args.telemetry_source,
        telemetry_interval_s=args.telemetry_interval,
        telemetry_throttle_field=args.telemetry_throttle_field or None,
        telemetry_artifact_path=args.telemetry_artifact or None,
        network_profiles_ref=args.network_profiles or None,
        visible_slots=args.visible_slots,
        missing_metrics=None,
    )
    out_path = Path(args.output) if args.output else Path(args.runs_dir) / MANIFEST_JSON_NAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


def _to_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Schedule generator and summary aggregator for comparative Colab Pre-Cluster Validation."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_p = sub.add_parser("plan", help="Generate comparative_manifest.json.")
    plan_p.add_argument("--runs-dir", required=True)
    plan_p.add_argument("--output", default="")
    plan_p.add_argument("--mode", default=DEFAULT_MODE, choices=(SMOKE_MODE, FULL_MODE),
                        help="smoke: tiny fast preset; full: full study (default: full).")
    plan_p.add_argument("--workloads", default="",
                        help="Comma-separated workloads (empty => mode preset).")
    plan_p.add_argument("--policies", default="",
                        help="Comma-separated policies (empty => mode preset).")
    plan_p.add_argument("--ranks", default="",
                        help="MPI rank counts (empty => dynamic: 1, 2, plus 4 when it fits).")
    plan_p.add_argument("--device", default="all")
    plan_p.add_argument("--algos", default="erad")
    plan_p.add_argument("--order", default="rotated", choices=VALID_ORDERS)
    plan_p.add_argument("--repetitions", type=int, default=0,
                        help="Timed repetitions (0 => mode default: 2 smoke / 5 full).")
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
    plan_p.add_argument("--current-ref", default="",
                        help="Label for the current/master ref side (default: baseline-ref).")
    plan_p.add_argument("--baseline-bin-dir", default="")
    plan_p.add_argument("--baseline-examples-dir", default="")
    plan_p.add_argument("--baseline-policies", default="")
    plan_p.add_argument("--candidate-policies", default="")
    plan_p.add_argument("--full-matrix-both-refs", action="store_true",
                        help="Run the full policy matrix on both refs (opt-in).")
    plan_p.add_argument("--iterations", type=int, default=None)
    plan_p.add_argument("--interval", type=int, default=None)
    plan_p.add_argument("--warmup-iters", type=int, default=None)
    plan_p.add_argument("--n", type=int, default=None)
    plan_p.add_argument("--precision", default="", choices=("", *VALID_PRECISIONS))
    plan_p.add_argument("--cpu-host-cores", type=int, default=None)
    plan_p.add_argument("--halo-sync", default="", choices=("", *VALID_HALO_SYNCS))
    plan_p.add_argument("--gather-final", type=int, default=None, choices=(0, 1))
    # Issue #40: resume / gate / telemetry / profiling-ref options.
    plan_p.add_argument("--resume", action="store_true",
                        help="Checkpoint/resume: skip completed (ref,workload,rank) units.")
    plan_p.add_argument("--allow-cross-session", action="store_true",
                        help="Allow resume across an incompatible session (recorded in manifest).")
    plan_p.add_argument("--allow-warn", action="store_true",
                        help="Allow WARN session verdict to be promoted to GO (recorded).")
    plan_p.add_argument("--session-profile", default="", help="Path to current session_profile.json.")
    plan_p.add_argument("--session-verdict", default="", help="Session verdict override (GO/WARN/NO-GO).")
    plan_p.add_argument("--session-compatible", default="",
                        help="compatible_for_relative_compare: true/false (default: not set).")
    plan_p.add_argument("--network-profiles", default="", help="Path to cluster_profiles.json.")
    plan_p.add_argument("--telemetry", action="store_true", default=True,
                        help="Enable continuous GPU telemetry (default on).")
    plan_p.add_argument("--no-telemetry", action="store_false", dest="telemetry",
                        help="Disable continuous GPU telemetry.")
    plan_p.add_argument("--telemetry-source", default="nvidia-smi",
                        help="Telemetry source: nvidia-smi or pynvml (default: nvidia-smi).")
    plan_p.add_argument("--telemetry-throttle-field", default="",
                        help="Probed throttle field to collect (event_reasons or throttle_reasons).")
    plan_p.add_argument("--telemetry-interval", type=int, default=1,
                        help="Telemetry sampling interval in seconds (default: 1).")
    plan_p.add_argument("--telemetry-artifact", default="",
                        help="Path to the hardware telemetry artifact.")
    plan_p.add_argument("--visible-slots", type=int, default=None,
                        help="Visible CPU slots for dynamic rank detection (default: os.cpu_count).")
    plan_p.set_defaults(func=_cmd_plan)

    agg_p = sub.add_parser("aggregate", help="Aggregate sample artifacts into comparative_summary.{csv,json}.")
    agg_p.add_argument("--runs-dir", required=True)
    agg_p.set_defaults(func=_cmd_aggregate)

    sum_p = sub.add_parser("summary", help="Build comparative_summary.json/.csv with stats, deltas/ratios (no verdict).")
    sum_p.add_argument("--runs-dir", required=True)
    sum_p.add_argument("--current-ref-side", default=None, help="Ref side treated as the current ref (e.g. baseline).")
    sum_p.set_defaults(func=_cmd_summary)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
