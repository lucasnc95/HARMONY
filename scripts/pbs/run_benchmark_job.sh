#!/usr/bin/env bash
set -euo pipefail

profile="${1:-}"
case "$profile" in
    erad_hwtopolb)
        default_benchmarks="kneighbor leanmd"
        ;;
    balance_modes)
        default_benchmarks="his ocean lu map cardiac"
        ;;
    *)
        echo "Error: expected profile erad_hwtopolb or balance_modes" >&2
        exit 2
        ;;
esac

if [[ -z "${PBS_O_WORKDIR:-}" || -z "${PBS_NODEFILE:-}" ]]; then
    echo "Error: PBS_O_WORKDIR and PBS_NODEFILE must be set by PBS" >&2
    exit 1
fi

HARMONY_ROOT="${HARMONY_ROOT:-$PBS_O_WORKDIR}"
cd "$PBS_O_WORKDIR"
export ONE_RANK_PER_NODE=0
# shellcheck disable=SC1091
source "$HARMONY_ROOT/scripts/pbs/job_env.sh"

benchmarks="${BENCH_BENCHMARKS:-$default_benchmarks}"
policies="${BENCH_POLICIES:-}"
if [[ "$profile" == "balance_modes" && -z "$policies" ]]; then
    policies="off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive"
fi
iterations="${BENCH_ITERATIONS:-20}"
repetitions="${BENCH_REPETITIONS:-2}"
seeds="${BENCH_SEEDS:-123}"
scale="${BENCH_SCALE:-small}"
bench_n="${BENCH_N:-250000}"
bench_timeout="${BENCH_TIMEOUT_SECONDS:-180}"
requested_nps="${BENCH_NPS:-2 4 8}"
read -r -a np_values <<< "$requested_nps"
if [[ ${#np_values[@]} -eq 0 ]]; then
    echo "Error: BENCH_NPS must contain at least one of 2, 4, or 8" >&2
    exit 1
fi

bin_dir="$HARMONY_ROOT/bin"
halo_bin="$HARMONY_ROOT/tests/bin/test_async_halo_opencl"
if [[ ! -x "$halo_bin" && -x "$bin_dir/test_async_halo_opencl" ]]; then
    halo_bin="$bin_dir/test_async_halo_opencl"
fi
for binary in "$bin_dir/topo_probe" "$halo_bin"; do
    if [[ ! -x "$binary" ]]; then
        echo "Error: Missing prebuilt binary: $binary" >&2
        echo "Build on the frontend using: ./build.sh all" >&2
        exit 1
    fi
done

job_id="${PBS_JOBID:-manual_$(date +%Y%m%d_%H%M%S)}"
job_id="${job_id//[^A-Za-z0-9._-]/_}"
output_root="$HARMONY_ROOT/results/benchmark_run_${profile}_${job_id}"
mkdir -p "$output_root"
nodefile_dir="$(mktemp -d "${TMPDIR:-/tmp}/harmony_${profile}.XXXXXX")"
trap 'rm -rf -- "$nodefile_dir"' EXIT
allocation_nodefile="$PBS_NODEFILE"

make_nodefile() {
    local np="$1"
    local target="$2"
    awk -v np="$np" '
        {
            host = $0
            sub(/\..*/, "", host)
            sub(/\[.*/, "", host)
            if (host != "compute-0-2" && host != "compute-3-6" && host != "compute-1-0") {
                invalid = 1
            }
            counts[host]++
            lines[host, counts[host]] = $0
            all[NR] = $0
        }
        END {
            if (invalid || counts["compute-0-2"] != 3 ||
                counts["compute-3-6"] != 3 || counts["compute-1-0"] != 2) {
                print "Error: expected PBS slots 3+3+2 on compute-0-2, compute-3-6, compute-1-0" > "/dev/stderr"
                exit 1
            }
            if (np == 2) {
                print lines["compute-0-2", 1]
                print lines["compute-3-6", 1]
            } else if (np == 4) {
                print lines["compute-0-2", 1]
                print lines["compute-0-2", 2]
                print lines["compute-3-6", 1]
                print lines["compute-1-0", 1]
            } else if (np == 8) {
                for (i = 1; i <= NR; i++) print all[i]
            } else {
                print "Error: BENCH_NPS supports only 2, 4, and 8" > "/dev/stderr"
                exit 1
            }
        }
    ' "$allocation_nodefile" > "$target"
}

validated_nps=()
for np in "${np_values[@]}"; do
    case "$np" in
        2|4|8) ;;
        *)
            echo "Error: BENCH_NPS may contain only 2, 4, and 8; got '$np'" >&2
            exit 1
            ;;
    esac
    case " ${validated_nps[*]} " in
        *" $np "*)
            echo "Error: BENCH_NPS contains duplicate value '$np'" >&2
            exit 1
            ;;
    esac
    validated_nps+=("$np")
done

np2_nodefile="$nodefile_dir/nodefile.2"
np8_nodefile="$nodefile_dir/nodefile.8"
make_nodefile 2 "$np2_nodefile"
make_nodefile 8 "$np8_nodefile"

echo "=== Checking GPU/MIG visibility on the full allocation ==="
export PBS_NODEFILE="$np8_nodefile"
if ! run_mpi bash "$HARMONY_ROOT/scripts/pbs/rank_wrapper.sh" --check-gpus -- true < /dev/null; then
    echo "Error: GPU/MIG verification failed" >&2
    exit 1
fi

echo "=== Preflight on -np 2 ==="
export PBS_NODEFILE="$np2_nodefile"
preflight_budget="${PREFLIGHT_BUDGET_SECONDS:-60}"
if ! [[ "$preflight_budget" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: PREFLIGHT_BUDGET_SECONDS must be a positive integer" >&2
    exit 1
fi
preflight_deadline=$((SECONDS + preflight_budget))
remaining=$((preflight_deadline - SECONDS))
read -r -a launcher_cmd <<< "$LAUNCHER"
if [[ ${#launcher_cmd[@]} -eq 0 ]]; then
    echo "Error: LAUNCHER must not be empty" >&2
    exit 1
fi
timeout "${remaining}s" "${launcher_cmd[@]}" bash "$HARMONY_ROOT/scripts/pbs/rank_wrapper.sh" -- \
    "$bin_dir/topo_probe" --output-json "$output_root/topo_metrics_cluster.json" \
    > "$output_root/topo_probe.stdout"
python3 - "$output_root/topo_metrics_cluster.json" "$output_root/topo_probe.stdout" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as source:
        metrics = json.load(source)
except Exception as error:
    sys.stderr.write(f"Preflight error: failed to parse topology metrics: {error}\n")
    sys.exit(1)

if metrics.get("synthetic", True):
    sys.stderr.write("Preflight error: topology probe reported synthetic metrics\n")
    sys.exit(1)
if len(metrics.get("pcie_latency_ns", [])) != 2:
    sys.stderr.write("Preflight error: expected exactly two measured OpenCL GPUs\n")
    sys.exit(1)
if len(metrics.get("mpi_latency_ns", [])) != 4:
    sys.stderr.write("Preflight error: expected a four-entry MPI latency matrix\n")
    sys.exit(1)

counts = None
with open(sys.argv[2], encoding="utf-8") as stdout_log:
    for line in stdout_log:
        if line.startswith("rank_device_counts="):
            try:
                counts = [int(value) for value in line.split("=", 1)[1].strip().split(",")]
            except ValueError:
                pass
if counts is None or len(counts) != 2 or any(count != 1 for count in counts):
    sys.stderr.write(f"Preflight error: expected one OpenCL GPU on each of two ranks, got {counts}\n")
    sys.exit(1)
PY
remaining=$((preflight_deadline - SECONDS))
if [[ "$remaining" -lt 1 ]]; then
    echo "Error: preflight budget of ${preflight_budget}s exhausted before asynchronous halo test" >&2
    exit 1
fi
timeout "${remaining}s" "${launcher_cmd[@]}" bash "$HARMONY_ROOT/scripts/pbs/rank_wrapper.sh" -- \
    "$halo_bin" --require-gpu --timeout-seconds "$remaining"

runner_args=(
    --bin-dir "$bin_dir"
    --test-bin-dir "$(dirname "$halo_bin")"
    --n "$bench_n"
    --iterations "$iterations"
    --seeds "$seeds"
    --scale "$scale"
    --timeout "$bench_timeout"
    --launcher "$LAUNCHER"
    --skip-preflight
)
if [[ -n "${BENCH_ALGOS:-}" ]]; then
    runner_args+=(--algos "$BENCH_ALGOS")
fi
if [[ -n "${BENCH_REBALANCE_THRESHOLD:-}" ]]; then
    runner_args+=(--rebalance-threshold "$BENCH_REBALANCE_THRESHOLD")
fi
if [[ -n "${BENCH_STATS_INTERVAL:-}" ]]; then
    runner_args+=(--stats-interval "$BENCH_STATS_INTERVAL")
fi

job_failed=0
for np in "${validated_nps[@]}"; do
    active_nodefile="$nodefile_dir/nodefile.$np"
    make_nodefile "$np" "$active_nodefile"
    export PBS_NODEFILE="$active_nodefile"
    echo "=== Running $profile with -np $np ==="

    args=("${runner_args[@]}")
    args+=(--output-dir "$output_root/np-$np" --benchmarks "$benchmarks" --repetitions "$repetitions")
    if [[ -n "$policies" ]]; then
        args+=(--policies "$policies")
    fi

    runner_exit_code=0
    bash "$HARMONY_ROOT/benchmarks/run_super_matrix.sh" "${args[@]}" || runner_exit_code=$?
    analyzer_exit_code=0
    python3 "$HARMONY_ROOT/benchmarks/analyze_super_matrix.py" \
        --output-dir "$output_root/np-$np" \
        --iterations "$iterations" || analyzer_exit_code=$?

    if [[ "$runner_exit_code" -ne 0 || "$analyzer_exit_code" -ne 0 ]]; then
        echo "Error: -np $np failed (runner=$runner_exit_code, analyzer=$analyzer_exit_code)" >&2
        job_failed=1
    fi
done

if [[ "$job_failed" -ne 0 ]]; then
    exit 1
fi
echo "=== $profile job completed successfully ==="
