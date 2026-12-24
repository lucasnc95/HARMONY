#!/usr/bin/env bash
# ==============================================================================
# HARMONY Pre-Cluster Validation: Comparative Baseline-vs-Adaptive Runner
# Runs scaled-for-Colab configurations of scientific workloads (his, ocean, lu,
# map, cardiac) plus kneighbor and leanmd across baseline policies vs adaptive
# (and optional baseline git ref A/B binary comparison) using untimed warm-up
# followed by paired Unprofiled Repetitions (Rotated Matrix or policy A/B/A Test).
#
# Issue #40 additions: --mode smoke|full presets with --workloads/--ranks/--policies
# filters, dynamic rank detection with per-run oversubscribed marking, A/B worktree
# builds recording ref/commit SHA/worktree path/binary hash per side, checkpoint/
# resume by (ref, workload, rank), continuous GPU telemetry, and an enriched
# comparative_manifest.json (session verdict, refs, matrix, node model, telemetry,
# network-profiles ref, feedback-bias and boundary notes, missing_metrics).
#
# ADR-0002 Operational Boundary & Build Scope:
#   Executes on a single-node virtualized Colab GPU with oversubscribed MPI
#   ranks. Results validate functional correctness, stability, and relative
#   behavior only; they cannot substitute multi-node PBS cluster evaluations
#   or support cluster scalability or speedup claims. Unlike PBS compute-node
#   scripts (where compilation is forbidden), --baseline-ref builds an isolated
#   temporary git worktree locally in the Colab session per ADR-0002.
# ==============================================================================
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "${script_dir}/.." && pwd)"

BIN_DIR="${BIN_DIR:-${COLAB_BIN_DIR:-${root_dir}/bin}}"
EXAMPLES_DIR="${EXAMPLES_DIR:-${root_dir}/examples}"
RUNS_DIR="${RUNS_DIR:-${root_dir}/runs/colab_compare_$(date +%Y%m%d_%H%M%S)}"
MPI_LAUNCHER="${MPI_LAUNCHER:-mpirun}"
WORKLOADS="${WORKLOADS:-}"
POLICIES="${POLICIES:-}"
RANKS="${RANKS:-}"
DEVICE="${DEVICE:-all}"
ALGOS="${ALGOS:-erad}"
ORDER="${ORDER:-rotated}"
REPETITIONS="${REPETITIONS:-}"
SCALE="${SCALE:-small}"
SEED="${SEED:-42}"
STATS_INTERVAL="${STATS_INTERVAL:-10}"
STATS_INTERVAL_SET=0
STENCIL_IMPL="${STENCIL_IMPL:-both}"
STENCIL_IMPL_SET=0
PRECISION="${PRECISION:-}"
CPU_HOST_CORES="${CPU_HOST_CORES:-}"
HALO_SYNC="${HALO_SYNC:-}"
GATHER_FINAL="${GATHER_FINAL:-}"
PROFILING_FILE="${PROFILING_FILE:-}"
BASELINE_REF="${BASELINE_REF:-}"
CANDIDATE_REF="${CANDIDATE_REF:-HEAD}"
CURRENT_REF="${CURRENT_REF:-}"
BASELINE_POLICIES="${BASELINE_POLICIES:-}"
CANDIDATE_POLICIES="${CANDIDATE_POLICIES:-}"
ITERATIONS_OVERRIDE=""
INTERVAL_OVERRIDE=""
WARMUP_ITERS_OVERRIDE=""
N_OVERRIDE=""
MODE="${MODE:-full}"
RESUME=0
ALLOW_CROSS_SESSION=0
ALLOW_WARN=0
SESSION_PROFILE="${SESSION_PROFILE:-}"
SESSION_VERDICT="${SESSION_VERDICT:-}"
SESSION_COMPATIBLE="${SESSION_COMPATIBLE:-}"
FULL_MATRIX_BOTH_REFS=0
NETWORK_PROFILES="${NETWORK_PROFILES:-}"
TELEMETRY_SOURCE="${TELEMETRY_SOURCE:-nvidia-smi}"
TELEMETRY_INTERVAL="${TELEMETRY_INTERVAL:-1}"
TELEMETRY_THROTTLE_FIELD="${TELEMETRY_THROTTLE_FIELD:-}"
TELEMETRY_ARTIFACT="${TELEMETRY_ARTIFACT:-}"
VISIBLE_SLOTS="${VISIBLE_SLOTS:-}"

dry_run=0
enable_telemetry=1
worktree_created=0
baseline_worktree=""
telemetry_pid=""

require_arg() {
    local opt="$1"
    local argc="$2"
    if [[ "${argc}" -lt 2 ]]; then
        echo "ERROR: Option ${opt} requires an argument." >&2
        exit 1
    fi
}

stop_telemetry() {
    if [[ -n "${telemetry_pid}" ]]; then
        if command -v pkill >/dev/null 2>&1; then
            pkill -TERM -P "${telemetry_pid}" 2>/dev/null || true
        fi
        if kill -0 "${telemetry_pid}" 2>/dev/null; then
            kill "${telemetry_pid}" 2>/dev/null || true
        fi
        wait "${telemetry_pid}" 2>/dev/null || true
        telemetry_pid=""
    fi
}

cleanup_on_exit() {
    stop_telemetry
    if [[ "${worktree_created}" -eq 1 && -n "${baseline_worktree}" && -d "${baseline_worktree}" ]]; then
        git -C "${root_dir}" worktree remove --force "${baseline_worktree}" >/dev/null 2>&1 || rm -rf "${baseline_worktree}"
        worktree_created=0
    fi
}
trap cleanup_on_exit EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            dry_run=1
            shift
            ;;
        --telemetry)
            enable_telemetry=1
            shift
            ;;
        --no-telemetry)
            enable_telemetry=0
            shift
            ;;
        --mode)
            require_arg "$1" "$#"
            MODE="$2"
            shift 2
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        --allow-cross-session)
            ALLOW_CROSS_SESSION=1
            shift
            ;;
        --allow-warn)
            ALLOW_WARN=1
            shift
            ;;
        --session-profile)
            require_arg "$1" "$#"
            SESSION_PROFILE="$2"
            shift 2
            ;;
        --session-verdict)
            require_arg "$1" "$#"
            SESSION_VERDICT="$2"
            shift 2
            ;;
        --session-compatible)
            require_arg "$1" "$#"
            SESSION_COMPATIBLE="$2"
            shift 2
            ;;
        --current-ref)
            require_arg "$1" "$#"
            CURRENT_REF="$2"
            shift 2
            ;;
        --full-matrix-both-refs)
            FULL_MATRIX_BOTH_REFS=1
            shift
            ;;
        --network-profiles)
            require_arg "$1" "$#"
            NETWORK_PROFILES="$2"
            shift 2
            ;;
        --telemetry-source)
            require_arg "$1" "$#"
            TELEMETRY_SOURCE="$2"
            shift 2
            ;;
        --telemetry-interval)
            require_arg "$1" "$#"
            TELEMETRY_INTERVAL="$2"
            shift 2
            ;;
        --telemetry-throttle-field)
            require_arg "$1" "$#"
            TELEMETRY_THROTTLE_FIELD="$2"
            shift 2
            ;;
        --telemetry-artifact)
            require_arg "$1" "$#"
            TELEMETRY_ARTIFACT="$2"
            shift 2
            ;;
        --visible-slots)
            require_arg "$1" "$#"
            VISIBLE_SLOTS="$2"
            shift 2
            ;;
        --workloads)
            require_arg "$1" "$#"
            WORKLOADS="$2"
            shift 2
            ;;
        --policies)
            require_arg "$1" "$#"
            POLICIES="$2"
            shift 2
            ;;
        --ranks)
            require_arg "$1" "$#"
            RANKS="$2"
            shift 2
            ;;
        --device)
            require_arg "$1" "$#"
            DEVICE="$2"
            shift 2
            ;;
        --algo|--algos)
            require_arg "$1" "$#"
            ALGOS="$2"
            shift 2
            ;;
        --order)
            require_arg "$1" "$#"
            ORDER="$2"
            shift 2
            ;;
        --repetitions|--reps)
            require_arg "$1" "$#"
            REPETITIONS="$2"
            shift 2
            ;;
        --scale)
            require_arg "$1" "$#"
            SCALE="$2"
            shift 2
            ;;
        --seed)
            require_arg "$1" "$#"
            SEED="$2"
            shift 2
            ;;
        --iterations|--steps)
            require_arg "$1" "$#"
            ITERATIONS_OVERRIDE="$2"
            shift 2
            ;;
        --interval|--balance-interval)
            require_arg "$1" "$#"
            INTERVAL_OVERRIDE="$2"
            shift 2
            ;;
        --warmup-iters)
            require_arg "$1" "$#"
            WARMUP_ITERS_OVERRIDE="$2"
            shift 2
            ;;
        --n)
            require_arg "$1" "$#"
            N_OVERRIDE="$2"
            shift 2
            ;;
        --stats-interval)
            require_arg "$1" "$#"
            STATS_INTERVAL="$2"
            STATS_INTERVAL_SET=1
            shift 2
            ;;
        --stencil-impl)
            require_arg "$1" "$#"
            STENCIL_IMPL="$2"
            STENCIL_IMPL_SET=1
            shift 2
            ;;
        --precision)
            require_arg "$1" "$#"
            PRECISION="$2"
            shift 2
            ;;
        --cpu-host-cores)
            require_arg "$1" "$#"
            CPU_HOST_CORES="$2"
            shift 2
            ;;
        --halo-sync)
            require_arg "$1" "$#"
            HALO_SYNC="$2"
            shift 2
            ;;
        --gather-final)
            require_arg "$1" "$#"
            GATHER_FINAL="$2"
            shift 2
            ;;
        --profiling-file)
            require_arg "$1" "$#"
            PROFILING_FILE="$2"
            shift 2
            ;;
        --baseline-ref)
            require_arg "$1" "$#"
            BASELINE_REF="$2"
            shift 2
            ;;
        --candidate-ref)
            require_arg "$1" "$#"
            CANDIDATE_REF="$2"
            shift 2
            ;;
        --baseline-policies)
            require_arg "$1" "$#"
            BASELINE_POLICIES="$2"
            shift 2
            ;;
        --candidate-policies)
            require_arg "$1" "$#"
            CANDIDATE_POLICIES="$2"
            shift 2
            ;;
        --bin-dir)
            require_arg "$1" "$#"
            BIN_DIR="$2"
            shift 2
            ;;
        --examples-dir)
            require_arg "$1" "$#"
            EXAMPLES_DIR="$2"
            shift 2
            ;;
        --runs-dir)
            require_arg "$1" "$#"
            RUNS_DIR="$2"
            shift 2
            ;;
        --launcher)
            require_arg "$1" "$#"
            MPI_LAUNCHER="$2"
            shift 2
            ;;
        -h|--help)
            cat << 'EOF'
Usage: colab/run_comparative_benchmarks.sh [OPTIONS]

Comparative baseline-vs-adaptive Pre-Cluster Validation runner for Google Colab.

ADR-0002 Operational Boundary:
  Single-node virtualized Colab GPU runs with oversubscribed MPI ranks validate
  functional correctness, stability, and relative policy behavior only. They
  cannot substitute multi-node PBS cluster evaluations or speedup claims.

Issue #40: comparative runner + continuous telemetry. Runs are confined to colab/;
the frozen runtime core (include/harmony/, src/) is never modified.

Options:
  --dry-run                     Write comparative_manifest.json and print plan without running MPI or builds
  --mode smoke|full             Run preset: smoke = tiny fast subset; full = full study (default: full)
  --workloads <csv>             Subset of: his,ocean,lu,map,cardiac,kneighbor,leanmd
  --policies <csv>              Subset of: off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive
  --ranks <csv>                 MPI rank counts (empty => dynamic: 1, 2, plus 4 when it fits)
  --device <all|gpu|cpu>        OpenCL device selector (default: all)
  --algo <erad|hwtopolb>        Balance algorithm for kneighbor/leanmd (default: erad)
  --order <rotated|aba>         Unprofiled Repetition order: Rotated Matrix or policy A/B/A Test (default: rotated)
  --repetitions <N>             Number of timed Unprofiled Repetitions (smoke=2, full=5 when not set)
  --scale <small|medium|large|paper>  Preset size (default: small; paper matches scripts/pbs/ cluster jobs)
  --seed <N>                    Base deterministic seed (default: 42)
  --iterations <N>              Override workload iteration count
  --interval <N>                Override rebalance interval
  --warmup-iters <N>            Override untimed warm-up iteration count (or cardiac time)
  --n <N>                       Override element count for map/kneighbor/leanmd
  --precision <float|double>    Floating-point precision override for scientific examples
  --cpu-host-cores <N>          Cores of each CPU device left to the MPI process
  --halo-sync <overlap|local|global>  Halo synchronization mode for scientific examples
  --gather-final <0|1>          Toggle final gather (0 matches PBS paper jobs; 1 enables checksum/compare)
  --stats-interval <N>          Interval for runtime progress stats (default: 10; 0 in paper scale)
  --stencil-impl <both|harmony> stencil2d execution mode (default: both; harmony in paper scale)
  --profiling-file <PATH>       Migration profile file passed to *_profiled and adaptive policies
  --baseline-ref <GIT_REF>      Optional git ref built in a temporary worktree for A/B binary comparison
  --current-ref <GIT_REF>       Label for the current/master ref side (default: --baseline-ref)
  --baseline-policies <csv>     Policies executed on --baseline-ref binary (default: dynamic_threshold only)
  --candidate-policies <csv>    Policies executed on current binary (default: all --policies)
  --full-matrix-both-refs       Run the full policy matrix on both refs (opt-in)
  --resume                      Checkpoint/resume: skip completed (ref,workload,rank) units
  --allow-cross-session         Allow resume across an incompatible session (recorded in manifest)
  --allow-warn                  Allow WARN session verdict to be promoted to GO (recorded)
  --session-profile <PATH>      Path to current session_profile.json (for --resume)
  --session-verdict <VERDICT>   Session verdict override (GO/WARN/NO-GO)
  --session-compatible <bool>   compatible_for_relative_compare: true/false
  --network-profiles <PATH>     Path to cluster_profiles.json (default: colab/cluster_profiles.json)
  --telemetry / --no-telemetry  Enable or disable continuous GPU telemetry (default: on)
  --telemetry-source <src>      Telemetry source: nvidia-smi (pynvml not yet implemented; default: nvidia-smi)
  --telemetry-interval <N>      Telemetry sampling interval in seconds (default: 1)
  --telemetry-throttle-field <field>  Probed throttle field (overrides auto-probe)
  --telemetry-artifact <PATH>   Path to the hardware telemetry artifact
  --visible-slots <N>           Visible CPU slots for dynamic rank detection (default: os.cpu_count)
  --bin-dir <DIR>               Directory containing benchmark binaries (default: bin/)
  --examples-dir <DIR>          Directory containing example binaries (default: examples/)
  --runs-dir <DIR>              Output directory for logs and summary artifacts
  --launcher <CMD>              MPI launcher command (default: mpirun)
  -h, --help                    Show this help message and exit
EOF
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

# ==============================================================================
# Issue #40 mode presets: smoke = tiny fast subset; full = full study.
# ==============================================================================
if [[ "${MODE}" == "smoke" ]]; then
    WORKLOADS="${WORKLOADS:-kneighbor,ocean}"
    POLICIES="${POLICIES:-off,dynamic_threshold,adaptive}"
    CANDIDATE_POLICIES="${CANDIDATE_POLICIES:-${POLICIES}}"
    BASELINE_POLICIES="${BASELINE_POLICIES:-dynamic_threshold}"
    REPETITIONS="${REPETITIONS:-2}"
    SCALE="${SCALE:-small}"
elif [[ "${MODE}" == "full" ]]; then
    WORKLOADS="${WORKLOADS:-his,ocean,lu,map,cardiac,kneighbor,leanmd}"
    POLICIES="${POLICIES:-off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive}"
    CANDIDATE_POLICIES="${CANDIDATE_POLICIES:-${POLICIES}}"
    BASELINE_POLICIES="${BASELINE_POLICIES:-dynamic_threshold}"
    REPETITIONS="${REPETITIONS:-5}"
    SCALE="${SCALE:-small}"
else
    echo "ERROR: Unknown --mode ${MODE} (expected smoke|full)" >&2
    exit 1
fi

# --full-matrix-both-refs opt-in: baseline runs the same full matrix as candidate.
if [[ "${FULL_MATRIX_BOTH_REFS}" -eq 1 ]]; then
    BASELINE_POLICIES="${CANDIDATE_POLICIES}"
fi

# Cluster PBS parity defaults when --scale paper is selected.
if [[ "${SCALE}" == "paper" ]]; then
    if [[ "${STENCIL_IMPL_SET}" -eq 0 ]]; then
        STENCIL_IMPL="harmony"
    fi
    if [[ "${STATS_INTERVAL_SET}" -eq 0 ]]; then
        STATS_INTERVAL="0"
    fi
    if [[ -z "${RANKS}" ]]; then
        RANKS="1"
    fi
fi

# ==============================================================================
# Issue #40 dynamic rank detection from visible vCPUs/slots.
# Default set: 1 (policy-overhead check, non-balancing), 2 (small/degenerate),
# and 4 when it fits without oversubscription. oversubscribed is recorded per run.
# ==============================================================================
if [[ -z "${RANKS}" ]]; then
    if [[ -z "${VISIBLE_SLOTS}" ]]; then
        VISIBLE_SLOTS="$(nproc 2>/dev/null || echo 0)"
    fi
    RANKS="$(python3 - "${script_dir}" "${VISIBLE_SLOTS}" << 'PY'
import sys
sys.path.insert(0, sys.argv[1])
import comparative_summary as cs
print(",".join(map(str, cs.detect_default_ranks(int(sys.argv[2])))))
PY
)"
fi

mkdir -p "${RUNS_DIR}"
SUMMARY_HELPER="${script_dir}/comparative_summary.py"
MANIFEST_PATH="${RUNS_DIR}/comparative_manifest.json"
TEL_LOG="${RUNS_DIR}/hardware_telemetry.log"

# ==============================================================================
# Issue #40 resume P0 revalidation: compare current session to the prior run's
# session_profile.json; block on incompatible unless --allow-cross-session.
# ==============================================================================
SESSION_COMPATIBLE_RESOLVED="${SESSION_COMPATIBLE}"
if [[ "${RESUME}" -eq 1 ]]; then
    PRIOR_PROFILE="${RUNS_DIR}/session_profile.json"
    CURRENT_PROFILE="${SESSION_PROFILE:-${PRIOR_PROFILE}}"
    if [[ -f "${PRIOR_PROFILE}" && -f "${CURRENT_PROFILE}" ]]; then
        COMPAT="$(python3 - "${script_dir}" "${PRIOR_PROFILE}" "${CURRENT_PROFILE}" << 'PY'
import json, sys
sys.path.insert(0, sys.argv[1])
import session_audit as sa
prev = json.loads(open(sys.argv[2], encoding="utf-8").read())
curr = json.loads(open(sys.argv[3], encoding="utf-8").read())
print("true" if sa.diff_profiles(prev, curr).get("compatible_for_relative_compare") is True else "false")
PY
)"
        SESSION_COMPATIBLE_RESOLVED="${COMPAT}"
        if [[ "${SESSION_COMPATIBLE_RESOLVED}" == "false" && "${ALLOW_CROSS_SESSION}" -eq 0 ]]; then
            echo "ERROR: --resume blocked: current session is not compatible for relative comparison." >&2
            echo "       Re-run with --allow-cross-session to override (recorded in manifest)." >&2
            exit 1
        fi
    fi
fi

# ==============================================================================
# Issue #36 / #40 P0 session gate enforcement: block NO-GO always, and block
# WARN unless --allow-warn is explicitly supplied.
# ==============================================================================
EFFECTIVE_GATE_VERDICT="${SESSION_VERDICT}"
SESSION_PROFILE_RESOLVED="${SESSION_PROFILE}"
if [[ -z "${EFFECTIVE_GATE_VERDICT}" || -z "${SESSION_PROFILE_RESOLVED}" ]]; then
    GATE_PROFILE_PATH="${SESSION_PROFILE:-${RUNS_DIR}/session_profile.json}"
    if [[ -f "${GATE_PROFILE_PATH}" ]]; then
        [[ -z "${SESSION_PROFILE_RESOLVED}" ]] && SESSION_PROFILE_RESOLVED="${GATE_PROFILE_PATH}"
        if [[ -z "${EFFECTIVE_GATE_VERDICT}" ]]; then
            EFFECTIVE_GATE_VERDICT="$(python3 - "${GATE_PROFILE_PATH}" << 'PY'
import json, sys
from pathlib import Path
try:
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    print("")
    raise SystemExit(0)
verdict = data.get("verdict") or {}
print(verdict.get("effective_verdict") or verdict.get("raw_verdict") or "")
PY
)"
        fi
    fi
fi
if [[ "${EFFECTIVE_GATE_VERDICT}" == "NO-GO" ]]; then
    echo "ERROR: P0 session audit gate verdict is NO-GO; refusing to run comparative benchmarks." >&2
    exit 1
elif [[ "${EFFECTIVE_GATE_VERDICT}" == "WARN" && "${ALLOW_WARN}" -eq 0 ]]; then
    echo "ERROR: P0 session audit gate verdict is WARN; re-run with --allow-warn to override (recorded in manifest)." >&2
    exit 1
fi

# ==============================================================================
# Issue #40 telemetry: probe the supported throttle-reason field first, then the
# single long-running collector is started after planning (see below).
# ==============================================================================
if [[ "${enable_telemetry}" -eq 1 && -n "${TELEMETRY_SOURCE}" && "${TELEMETRY_SOURCE}" != "nvidia-smi" ]]; then
    echo "ERROR: Unsupported --telemetry-source '${TELEMETRY_SOURCE}'. Only 'nvidia-smi' is implemented (or pass --no-telemetry)." >&2
    exit 1
fi

PROBED_FIELD=""
if [[ "${enable_telemetry}" -eq 1 ]]; then
    PROBED_FIELD="$(python3 - "${script_dir}" "${TELEMETRY_SOURCE}" << 'PY'
import shutil, sys
sys.path.insert(0, sys.argv[1])
import telemetry_collector as tc
smi = sys.argv[2]
if smi != "nvidia-smi" or not shutil.which(smi):
    print("")
else:
    print(tc.probe_supported_throttle_field(nvidia_smi=smi) or "")
PY
)"
    TELEMETRY_THROTTLE_FIELD="${TELEMETRY_THROTTLE_FIELD:-${PROBED_FIELD}}"
fi

# In live paper-scale runs without an explicit --profiling-file, measure the
# migration profile once (matching scripts/pbs/paper_run.sh and adaptive_n*.pbs)
# so *_profiled and adaptive policies use real measured transfer costs.
if [[ "${dry_run}" -eq 0 && "${SCALE}" == "paper" && -z "${PROFILING_FILE}" ]]; then
    if [[ ",${POLICIES}," == *"_profiled,"* || ",${POLICIES}," == *",adaptive,"* ]]; then
        if [[ -x "${BIN_DIR}/migration_profiler" ]]; then
            mkdir -p "${RUNS_DIR}"
            auto_profile="${RUNS_DIR}/migration_profile.txt"
            first_rank="${RANKS%%,*}"
            first_rank="${first_rank:-1}"
            echo "Measuring migration profile: ${auto_profile} (np=${first_rank})"
            if "${MPI_LAUNCHER}" --allow-run-as-root --oversubscribe -np "${first_rank}" \
                "${BIN_DIR}/migration_profiler" "${auto_profile}" \
                > "${RUNS_DIR}/migration_profile.log" 2>&1 && [[ -s "${auto_profile}" ]]; then
                PROFILING_FILE="${auto_profile}"
            else
                echo "WARNING: migration_profiler failed; continuing with default cost model (see ${RUNS_DIR}/migration_profile.log)" >&2
            fi
        fi
    fi
fi

# ==============================================================================
# Plan: generate the enriched comparative_manifest.json.
# ==============================================================================
plan_cmd=(
    python3 "${SUMMARY_HELPER}" plan
    --runs-dir "${RUNS_DIR}" --output "${MANIFEST_PATH}"
    --mode "${MODE}"
    --workloads "${WORKLOADS}" --policies "${POLICIES}" --ranks "${RANKS}"
    --device "${DEVICE}" --algos "${ALGOS}" --order "${ORDER}"
    --repetitions "${REPETITIONS}" --scale "${SCALE}" --seed "${SEED}"
    --stats-interval "${STATS_INTERVAL}" --stencil-impl "${STENCIL_IMPL}"
    --launcher "${MPI_LAUNCHER}"
    --bin-dir "${BIN_DIR}" --examples-dir "${EXAMPLES_DIR}"
    --candidate-ref "${CANDIDATE_REF}"
    --telemetry-source "${TELEMETRY_SOURCE}"
    --telemetry-interval "${TELEMETRY_INTERVAL}"
    --telemetry-artifact "${TEL_LOG}"
)
[[ "${enable_telemetry}" -eq 0 ]] && plan_cmd+=(--no-telemetry)
[[ -n "${PROFILING_FILE}" ]] && plan_cmd+=(--profiling-file "${PROFILING_FILE}")
[[ -n "${BASELINE_REF}" ]] && plan_cmd+=(--baseline-ref "${BASELINE_REF}")
[[ -n "${CURRENT_REF}" ]] && plan_cmd+=(--current-ref "${CURRENT_REF}")
[[ -n "${BASELINE_POLICIES}" ]] && plan_cmd+=(--baseline-policies "${BASELINE_POLICIES}")
[[ -n "${CANDIDATE_POLICIES}" ]] && plan_cmd+=(--candidate-policies "${CANDIDATE_POLICIES}")
[[ -n "${ITERATIONS_OVERRIDE}" ]] && plan_cmd+=(--iterations "${ITERATIONS_OVERRIDE}")
[[ -n "${INTERVAL_OVERRIDE}" ]] && plan_cmd+=(--interval "${INTERVAL_OVERRIDE}")
[[ -n "${WARMUP_ITERS_OVERRIDE}" ]] && plan_cmd+=(--warmup-iters "${WARMUP_ITERS_OVERRIDE}")
[[ -n "${N_OVERRIDE}" ]] && plan_cmd+=(--n "${N_OVERRIDE}")
[[ -n "${PRECISION}" ]] && plan_cmd+=(--precision "${PRECISION}")
[[ -n "${CPU_HOST_CORES}" ]] && plan_cmd+=(--cpu-host-cores "${CPU_HOST_CORES}")
[[ -n "${HALO_SYNC}" ]] && plan_cmd+=(--halo-sync "${HALO_SYNC}")
[[ -n "${GATHER_FINAL}" ]] && plan_cmd+=(--gather-final "${GATHER_FINAL}")
[[ -n "${TELEMETRY_THROTTLE_FIELD}" ]] && plan_cmd+=(--telemetry-throttle-field "${TELEMETRY_THROTTLE_FIELD}")
[[ -n "${NETWORK_PROFILES}" ]] && plan_cmd+=(--network-profiles "${NETWORK_PROFILES}")
[[ -n "${VISIBLE_SLOTS}" ]] && plan_cmd+=(--visible-slots "${VISIBLE_SLOTS}")
[[ "${RESUME}" -eq 1 ]] && plan_cmd+=(--resume)
[[ "${ALLOW_CROSS_SESSION}" -eq 1 ]] && plan_cmd+=(--allow-cross-session)
[[ "${ALLOW_WARN}" -eq 1 ]] && plan_cmd+=(--allow-warn)
[[ -n "${SESSION_PROFILE_RESOLVED}" ]] && plan_cmd+=(--session-profile "${SESSION_PROFILE_RESOLVED}")
[[ -n "${EFFECTIVE_GATE_VERDICT}" ]] && plan_cmd+=(--session-verdict "${EFFECTIVE_GATE_VERDICT}")
[[ -n "${SESSION_COMPATIBLE_RESOLVED}" ]] && plan_cmd+=(--session-compatible "${SESSION_COMPATIBLE_RESOLVED}")
[[ "${FULL_MATRIX_BOTH_REFS}" -eq 1 ]] && plan_cmd+=(--full-matrix-both-refs)

"${plan_cmd[@]}"

echo "=== [Pre-Cluster Validation] Comparative Runner ==="
echo "ADR-0002 Boundary: Single-node Colab GPU runs cannot substitute multi-node PBS cluster speedup claims."
echo "Runs Dir:    ${RUNS_DIR}"
echo "Manifest:    ${MANIFEST_PATH}"
echo "Mode:        ${MODE} | Workloads: ${WORKLOADS}"
echo "Policies:    ${POLICIES} | Ranks: ${RANKS} | Device: ${DEVICE} | Order: ${ORDER} | Repetitions: ${REPETITIONS} | Scale: ${SCALE}"
if [[ -n "${BASELINE_REF}" ]]; then
    echo "Baseline Ref: ${BASELINE_REF} (temporary git worktree A/B binary comparison)"
fi
if [[ -n "${TELEMETRY_THROTTLE_FIELD}" ]]; then
    echo "Telemetry:   ${TELEMETRY_SOURCE} interval=${TELEMETRY_INTERVAL}s throttle_field=${TELEMETRY_THROTTLE_FIELD}"
else
    echo "Telemetry:   ${TELEMETRY_SOURCE} interval=${TELEMETRY_INTERVAL}s throttle_field=<none supported>"
fi

if [[ "${dry_run}" -eq 1 ]]; then
    python3 - "${MANIFEST_PATH}" << 'PY'
import json
import shlex
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
cfg = manifest["config"]
if cfg.get("baseline_ref"):
    wt = Path(manifest["runs_dir"]) / "baseline_worktree"
    print(f"[DRY-RUN] Baseline worktree: git worktree add --detach {shlex.quote(str(wt))} {shlex.quote(cfg['baseline_ref'])}")
    print(f"[DRY-RUN] Baseline build: (cd {shlex.quote(str(wt))} && bash ./build.sh all)")
samples = manifest["samples"]
warmups = [s for s in samples if not s["timed"]]
timed = [s for s in samples if s["timed"]]
print(f"[DRY-RUN] Planned {len(warmups)} untimed warm-up(s) and {len(timed)} timed Unprofiled Repetition(s).")
for s in samples:
    tag = "WARMUP" if not s["timed"] else f"TIMED r={s['repetition']}"
    if s.get("aba_slot"):
        tag += f" {s['aba_slot']}"
    cmd_str = " ".join(shlex.quote(c) for c in s["command"])
    print(f"[DRY-RUN] [{s['run_index']:03d}] {tag} {s['workload']} np={s['ranks']} {s['variant']}/{s['policy']} seed={s['seed']}: {cmd_str}")
print("=== [DRY-RUN] Comparative plan generated successfully ===")
PY
    exit 0
fi

if [[ -n "${BASELINE_REF}" ]]; then
    if ! git -C "${root_dir}" rev-parse --verify "${BASELINE_REF}^{commit}" >/dev/null 2>&1; then
        echo "ERROR: Baseline git ref not found: ${BASELINE_REF}" >&2
        exit 1
    fi
    baseline_worktree="${RUNS_DIR}/baseline_worktree"
    echo "--> Creating temporary baseline worktree at ${baseline_worktree} (${BASELINE_REF})..."
    git -C "${root_dir}" worktree add --detach "${baseline_worktree}" "${BASELINE_REF}"
    worktree_created=1
    echo "--> Building baseline ref with ./build.sh all..."
    (cd "${baseline_worktree}" && bash ./build.sh all)
    # Record baseline ref traceability (commit SHA, worktree path, binary hash) in the manifest.
    python3 - "${script_dir}" "${MANIFEST_PATH}" "${baseline_worktree}" "${BASELINE_REF}" "${root_dir}" << 'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import comparative_summary as cs

manifest_path, worktree, ref, root = sys.argv[2:6]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
workloads = manifest.get("matrix", {}).get("workloads", [])

sha = subprocess.check_output(
    ["git", "-C", root, "rev-parse", "--verify", f"{ref}^{{commit}}"], text=True
).strip()

bin_dir = str(Path(worktree) / "bin")
examples_dir = str(Path(worktree) / "examples")
hashes = cs._side_binary_hashes(workloads, bin_dir, examples_dir)

refs = manifest.setdefault("refs", {})
base = refs.setdefault("baseline", {})
base["commit_sha"] = sha
base["worktree_path"] = worktree
base["binary_hash"] = hashes
Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
fi

# Verify all required binaries exist before executing any sample.
python3 - "${MANIFEST_PATH}" << 'PY'
import json
import os
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
missing = sorted({s["binary"] for s in manifest["samples"] if not os.access(s["binary"], os.X_OK)})
if missing:
    print("ERROR: Missing or non-executable binaries:", file=sys.stderr)
    for b in missing:
        print(f"  - {b}", file=sys.stderr)
    sys.exit(1)
PY

# Start continuous GPU telemetry (single long-running collector; no per-sample spawning).
if [[ "${enable_telemetry}" -eq 1 && -n "${TELEMETRY_SOURCE}" ]]; then
    if [[ "${TELEMETRY_SOURCE}" != "nvidia-smi" ]]; then
        echo "ERROR: Unsupported --telemetry-source '${TELEMETRY_SOURCE}'. Only 'nvidia-smi' is implemented (or pass --no-telemetry)." >&2
        exit 1
    fi
    if [[ -n "$(command -v nvidia-smi 2>/dev/null)" ]]; then
        tel_cmd=()
        while IFS= read -r -d '' arg; do
            tel_cmd+=("${arg}")
        done < <(python3 - "${script_dir}" "${TEL_LOG}" "${TELEMETRY_INTERVAL}" "${TELEMETRY_THROTTLE_FIELD}" << 'PY'
import sys
sys.path.insert(0, sys.argv[1])
import telemetry_collector as tc
output_path, interval_s, throttle_field = sys.argv[2], int(sys.argv[3]), (sys.argv[4] or None)
cmd = tc.build_nvidia_smi_telemetry_cmd(
    "nvidia-smi", output_path, interval_s=interval_s, throttle_field=throttle_field,
)
sys.stdout.buffer.write(b"\0".join(str(a).encode("utf-8") for a in cmd) + b"\0")
PY
)
        if [[ "${#tel_cmd[@]}" -eq 0 ]]; then
            echo "ERROR: Failed to construct nvidia-smi telemetry command." >&2
            exit 1
        fi
        echo "--> Starting GPU telemetry sampler -> ${TEL_LOG} (field=${TELEMETRY_THROTTLE_FIELD:-none}, interval=${TELEMETRY_INTERVAL}s)"
        "${tel_cmd[@]}" >/dev/null 2>&1 &
        telemetry_pid="$!"
    fi
fi

sample_rc=0
python3 - "${MANIFEST_PATH}" "${RESUME}" << 'PY' || sample_rc=$?
import json
import subprocess
import sys
import time
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
samples = manifest["samples"]
resume = sys.argv[2] == "1"
failures = 0

# Checkpoint/resume: skip (ref, workload, rank) units whose timed samples are all complete.
completed_units = set()
if resume:
    from collections import defaultdict
    unit_samples = defaultdict(list)
    for s in samples:
        if s.get("timed"):
            unit_samples[(s.get("git_ref"), s.get("workload"), s.get("ranks"))].append(s)
    def _sample_succeeded(sample):
        mp = Path(sample.get("artifacts", {}).get("meta_json", ""))
        if not mp.is_file():
            return False
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return meta.get("exit_code") == 0

    for key, group in unit_samples.items():
        if all(_sample_succeeded(s) for s in group):
            completed_units.add(key)

for s in samples:
    s_dir = Path(s["sample_dir"])
    s_dir.mkdir(parents=True, exist_ok=True)
    arts = s["artifacts"]
    log_path = Path(arts["log"])
    meta_path = Path(arts["meta_json"])
    phase_label = "WARMUP" if not s["timed"] else f"TIMED r={s['repetition']}"
    unit_key = (s.get("git_ref"), s.get("workload"), s.get("ranks"))
    if resume and unit_key in completed_units:
        print(f"--> [{s['run_index']:03d}] SKIP (unit complete) {s['workload']} np={s['ranks']} {s['variant']}/{s['policy']}...")
        continue
    print(f"--> [{s['run_index']:03d}] {phase_label} {s['workload']} np={s['ranks']} {s['variant']}/{s['policy']} seed={s['seed']} oversubscribed={s.get('oversubscribed')}...")

    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(s["command"], stdout=log_fh, stderr=subprocess.STDOUT, check=False)
    elapsed_s = time.monotonic() - t0

    meta = {
        "sample_id": s["sample_id"],
        "exit_code": proc.returncode,
        "elapsed_s": round(elapsed_s, 6),
        "timed": s["timed"],
        "phase": s["phase"],
        "oversubscribed": s.get("oversubscribed"),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if proc.returncode != 0:
        failures += 1
        print(f"    FAIL (exit {proc.returncode}) -> {log_path}", file=sys.stderr)
    else:
        print(f"    OK ({elapsed_s:.2f}s)")

if failures:
    print(f"WARNING: {failures} sample(s) exited with non-zero status; recorded in summary artifacts.", file=sys.stderr)
    sys.exit(min(failures, 125))
PY

stop_telemetry

python3 "${SUMMARY_HELPER}" aggregate --runs-dir "${RUNS_DIR}"

# Normalize measured outputs into comparative_samples.csv and record missing_metrics
# in the comparative manifest (metrics_extract discover-first seam).
if [[ -f "${script_dir}/metrics_extract.py" ]]; then
    METRICS_MANIFEST="${RUNS_DIR}/metrics_manifest.json"
    if python3 "${script_dir}/metrics_extract.py" normalize \
            --manifest "${MANIFEST_PATH}" \
            --csv "${RUNS_DIR}/comparative_samples.csv" \
            --manifest-out "${METRICS_MANIFEST}" \
            --inputs-root "${RUNS_DIR}" >/dev/null; then
        python3 - "${MANIFEST_PATH}" "${METRICS_MANIFEST}" << 'PY'
import json
import sys
from pathlib import Path
manifest_path, metrics_manifest_path = sys.argv[1], sys.argv[2]
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
metrics_manifest = json.loads(Path(metrics_manifest_path).read_text(encoding="utf-8"))
manifest["missing_metrics"] = metrics_manifest.get("missing_metrics", manifest.get("missing_metrics", {}))
Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
    else
        echo "WARNING: metrics_extract.py normalize failed; keeping existing comparative_samples.csv." >&2
    fi
fi

echo "=== [Pre-Cluster Validation] Comparative run complete ==="
echo "CSV Summary:  ${RUNS_DIR}/comparative_summary.csv"
echo "JSON Summary: ${RUNS_DIR}/comparative_summary.json"
echo "Samples CSV:  ${RUNS_DIR}/comparative_samples.csv"
if [[ -n "${telemetry_pid}" || -f "${TEL_LOG}" ]]; then
    echo "Telemetry:    ${TEL_LOG}"
fi
exit "${sample_rc}"
