#!/usr/bin/env bash
# ==============================================================================
# HARMONY Pre-Cluster Validation: Comparative Baseline-vs-Adaptive Runner
# Runs scaled-for-Colab configurations of scientific workloads (his, ocean, lu,
# map, cardiac) plus kneighbor and leanmd across baseline policies vs adaptive
# (and optional baseline git ref A/B binary comparison) using untimed warm-up
# followed by paired Unprofiled Repetitions (Rotated Matrix or policy A/B/A Test).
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
WORKLOADS="${WORKLOADS:-his,ocean,lu,map,cardiac,kneighbor,leanmd}"
POLICIES="${POLICIES:-off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive}"
RANKS="${RANKS:-1,2}"
DEVICE="${DEVICE:-all}"
ALGOS="${ALGOS:-erad}"
ORDER="${ORDER:-rotated}"
REPETITIONS="${REPETITIONS:-3}"
SCALE="${SCALE:-small}"
SEED="${SEED:-42}"
STATS_INTERVAL="${STATS_INTERVAL:-10}"
STENCIL_IMPL="${STENCIL_IMPL:-both}"
PROFILING_FILE="${PROFILING_FILE:-}"
BASELINE_REF="${BASELINE_REF:-}"
CANDIDATE_REF="${CANDIDATE_REF:-HEAD}"
BASELINE_POLICIES="${BASELINE_POLICIES:-}"
CANDIDATE_POLICIES="${CANDIDATE_POLICIES:-}"
ITERATIONS_OVERRIDE=""
INTERVAL_OVERRIDE=""
WARMUP_ITERS_OVERRIDE=""
N_OVERRIDE=""
TELEMETRY_PROBE_SCRIPT="${TELEMETRY_PROBE_SCRIPT:-${root_dir}/benchmarks/telemetry_probe.sh}"
TELEMETRY_INTERVAL_S="${TELEMETRY_INTERVAL_S:-2}"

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
            shift 2
            ;;
        --stencil-impl)
            require_arg "$1" "$#"
            STENCIL_IMPL="$2"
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

Options:
  --dry-run                     Write comparative_manifest.json and print plan without running MPI or builds
  --workloads <csv>             Subset of: his,ocean,lu,map,cardiac,kneighbor,leanmd
  --policies <csv>              Subset of: off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive
  --ranks <csv>                 MPI rank counts to evaluate (default: 1,2)
  --device <all|gpu|cpu>        OpenCL device selector (default: all)
  --algo <erad|hwtopolb>        Balance algorithm for kneighbor/leanmd (default: erad)
  --order <rotated|aba>         Unprofiled Repetition order: Rotated Matrix or policy A/B/A Test (default: rotated)
  --repetitions <N>             Number of timed Unprofiled Repetitions (default: 3)
  --scale <small|medium|large>  Scaled-for-Colab preset size (default: small)
  --iterations <N>              Override workload iteration count
  --interval <N>                Override rebalance interval
  --warmup-iters <N>            Override untimed warm-up iteration count (or cardiac time)
  --n <N>                       Override element count for map/kneighbor/leanmd
  --stats-interval <N>          Interval for runtime progress stats (default: 10)
  --stencil-impl <both|harmony> stencil2d execution mode (default: both)
  --seed <N>                    Base deterministic seed (default: 42)
  --profiling-file <PATH>       Migration profile file passed to *_profiled policies
  --baseline-ref <GIT_REF>      Optional git ref built in a temporary worktree for A/B binary comparison
  --candidate-ref <GIT_REF>     Label for current checkout (default: HEAD)
  --baseline-policies <csv>     Policies executed on --baseline-ref binary (default: non-adaptive policies)
  --candidate-policies <csv>    Policies executed on current binary (default: all --policies)
  --bin-dir <DIR>               Directory containing benchmark binaries (default: bin/)
  --examples-dir <DIR>          Directory containing example binaries (default: examples/)
  --runs-dir <DIR>              Output directory for logs and summary artifacts
  --launcher <CMD>              MPI launcher command (default: mpirun)
  --telemetry / --no-telemetry  Enable or disable optional GPU telemetry sampler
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

mkdir -p "${RUNS_DIR}"
SUMMARY_HELPER="${script_dir}/comparative_summary.py"
MANIFEST_PATH="${RUNS_DIR}/comparative_manifest.json"

plan_cmd=(
    python3 "${SUMMARY_HELPER}" plan
    --runs-dir "${RUNS_DIR}"
    --output "${MANIFEST_PATH}"
    --workloads "${WORKLOADS}"
    --policies "${POLICIES}"
    --ranks "${RANKS}"
    --device "${DEVICE}"
    --algos "${ALGOS}"
    --order "${ORDER}"
    --repetitions "${REPETITIONS}"
    --scale "${SCALE}"
    --seed "${SEED}"
    --bin-dir "${BIN_DIR}"
    --examples-dir "${EXAMPLES_DIR}"
    --launcher "${MPI_LAUNCHER}"
    --stats-interval "${STATS_INTERVAL}"
    --stencil-impl "${STENCIL_IMPL}"
    --candidate-ref "${CANDIDATE_REF}"
)
[[ -n "${PROFILING_FILE}" ]] && plan_cmd+=(--profiling-file "${PROFILING_FILE}")
[[ -n "${BASELINE_REF}" ]] && plan_cmd+=(--baseline-ref "${BASELINE_REF}")
[[ -n "${BASELINE_POLICIES}" ]] && plan_cmd+=(--baseline-policies "${BASELINE_POLICIES}")
[[ -n "${CANDIDATE_POLICIES}" ]] && plan_cmd+=(--candidate-policies "${CANDIDATE_POLICIES}")
[[ -n "${ITERATIONS_OVERRIDE}" ]] && plan_cmd+=(--iterations "${ITERATIONS_OVERRIDE}")
[[ -n "${INTERVAL_OVERRIDE}" ]] && plan_cmd+=(--interval "${INTERVAL_OVERRIDE}")
[[ -n "${WARMUP_ITERS_OVERRIDE}" ]] && plan_cmd+=(--warmup-iters "${WARMUP_ITERS_OVERRIDE}")
[[ -n "${N_OVERRIDE}" ]] && plan_cmd+=(--n "${N_OVERRIDE}")

"${plan_cmd[@]}"

echo "=== [Pre-Cluster Validation] Comparative Runner ==="
echo "ADR-0002 Boundary: Single-node Colab GPU runs cannot substitute multi-node PBS cluster speedup claims."
echo "Runs Dir:    ${RUNS_DIR}"
echo "Manifest:    ${MANIFEST_PATH}"
echo "Workloads:   ${WORKLOADS}"
echo "Policies:    ${POLICIES}"
echo "Ranks:       ${RANKS} | Device: ${DEVICE} | Order: ${ORDER} | Repetitions: ${REPETITIONS} | Scale: ${SCALE}"
if [[ -n "${BASELINE_REF}" ]]; then
    echo "Baseline Ref: ${BASELINE_REF} (temporary git worktree A/B binary comparison)"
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

if [[ "${enable_telemetry}" -eq 1 && -x "${TELEMETRY_PROBE_SCRIPT}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    tel_log="${RUNS_DIR}/hardware_telemetry.log"
    echo "--> Starting optional GPU telemetry sampler -> ${tel_log}"
    (
        while true; do
            "${TELEMETRY_PROBE_SCRIPT}" >> "${tel_log}" 2>&1 || true
            sleep "${TELEMETRY_INTERVAL_S}"
        done
    ) &
    telemetry_pid="$!"
fi

sample_rc=0
python3 - "${MANIFEST_PATH}" << 'PY' || sample_rc=$?
import json
import subprocess
import sys
import time
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
samples = manifest["samples"]
failures = 0

for s in samples:
    s_dir = Path(s["sample_dir"])
    s_dir.mkdir(parents=True, exist_ok=True)
    arts = s["artifacts"]
    log_path = Path(arts["log"])
    meta_path = Path(arts["meta_json"])
    phase_label = "WARMUP" if not s["timed"] else f"TIMED r={s['repetition']}"
    print(f"--> [{s['run_index']:03d}] {phase_label} {s['workload']} np={s['ranks']} {s['variant']}/{s['policy']} seed={s['seed']}...")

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
echo "=== [Pre-Cluster Validation] Comparative run complete ==="
echo "CSV Summary:  ${RUNS_DIR}/comparative_summary.csv"
echo "JSON Summary: ${RUNS_DIR}/comparative_summary.json"
exit "${sample_rc}"
