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
# Pin LIMC / OpenHPC modules consistently with job_harmony_super.pbs (never purge).
MODULES="${MODULES-gnu13/13.2.0 openmpi5/5.0.5 prun/2.2}"
export ONE_RANK_PER_NODE=0
# shellcheck disable=SC1091
source "$HARMONY_ROOT/scripts/pbs/job_env.sh"

benchmarks="${BENCH_BENCHMARKS:-$default_benchmarks}"
policies="${BENCH_POLICIES:-}"
if [[ "$profile" == "balance_modes" && -z "$policies" ]]; then
    policies="off,static_threshold,static_profiled,dynamic_threshold,dynamic_profiled,adaptive"
fi
iterations="${BENCH_ITERATIONS:-100}"
seeds="${BENCH_SEEDS:-123}"
requested_scales="${BENCH_SCALES:-medium large}"
bench_timeout="${BENCH_TIMEOUT_SECONDS:-180}"
stats_interval="${BENCH_STATS_INTERVAL:-1000}"
examples_dir="${BENCH_EXAMPLES_DIR:-$HARMONY_ROOT/examples}"
requested_nps="${BENCH_NPS:-2 4 8}"

read -r -a scale_values <<< "$requested_scales"
if [[ ${#scale_values[@]} -eq 0 ]]; then
    echo "Error: BENCH_SCALES must contain at least one of small, medium, or large" >&2
    exit 1
fi
validated_scales=()
for sc in "${scale_values[@]}"; do
    case "$sc" in
        small|medium|large) ;;
        *)
            echo "Error: BENCH_SCALES may contain only small, medium, and large; got '$sc'" >&2
            exit 1
            ;;
    esac
    case " ${validated_scales[*]} " in
        *" $sc "*)
            echo "Error: BENCH_SCALES contains duplicate value '$sc'" >&2
            exit 1
            ;;
    esac
    validated_scales+=("$sc")
done

repetitions_for_scale() {
    local sc="$1"
    if [[ -n "${BENCH_REPETITIONS:-}" ]]; then
        echo "$BENCH_REPETITIONS"
        return
    fi
    case "$sc" in
        medium) echo "${BENCH_MEDIUM_REPETITIONS:-3}" ;;
        large) echo "${BENCH_LARGE_REPETITIONS:-2}" ;;
        small) echo "${BENCH_SMALL_REPETITIONS:-2}" ;;
    esac
}

problem_n_for_scale() {
    local sc="$1"
    if [[ -n "${BENCH_N:-}" ]]; then
        echo "$BENCH_N"
        return
    fi
    case "$sc" in
        medium) echo "${BENCH_MEDIUM_N:-1000000}" ;;
        large) echo "${BENCH_LARGE_N:-2000000}" ;;
        small) echo "${BENCH_SMALL_N:-250000}" ;;
    esac
}
read -r -a np_values <<< "$requested_nps"
if [[ ${#np_values[@]} -eq 0 ]]; then
    echo "Error: BENCH_NPS must contain at least one of 2, 4, or 8" >&2
    exit 1
fi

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

preflight_budget="${PREFLIGHT_BUDGET_SECONDS:-60}"
if ! [[ "$preflight_budget" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: PREFLIGHT_BUDGET_SECONDS must be a positive integer" >&2
    exit 1
fi

bin_dir="$HARMONY_ROOT/bin"
halo_bin="$HARMONY_ROOT/tests/bin/test_async_halo_opencl"
if [[ ! -x "$halo_bin" && -x "$bin_dir/test_async_halo_opencl" ]]; then
    halo_bin="$bin_dir/test_async_halo_opencl"
fi

resolve_workload_binary() {
    local wl="$1"
    case "$wl" in
        kneighbor|leanmd)
            echo "$bin_dir/$wl"
            ;;
        his)
            if [[ -x "$examples_dir/his/bin/his" ]]; then
                echo "$examples_dir/his/bin/his"
            else
                echo "$bin_dir/his"
            fi
            ;;
        ocean|lu|map)
            if [[ -x "$examples_dir/stencil2d/bin/stencil2d" ]]; then
                echo "$examples_dir/stencil2d/bin/stencil2d"
            else
                echo "$bin_dir/stencil2d"
            fi
            ;;
        cardiac)
            if [[ -x "$examples_dir/cardiac_tissue/bin/cardiac_tissue" ]]; then
                echo "$examples_dir/cardiac_tissue/bin/cardiac_tissue"
            else
                echo "$bin_dir/cardiac_tissue"
            fi
            ;;
        *)
            echo ""
            ;;
    esac
}

verify_required_binaries() {
    local required=("$bin_dir/topo_probe" "$halo_bin")
    local cleaned="${benchmarks//,/ }"
    local wl=""
    local wl_bin=""
    local -a wl_list=()
    read -r -a wl_list <<< "$cleaned"
    for wl in "${wl_list[@]}"; do
        wl_bin="$(resolve_workload_binary "$wl")"
        if [[ -z "$wl_bin" ]]; then
            echo "Error: Unsupported benchmark '$wl'" >&2
            exit 1
        fi
        required+=("$wl_bin")
    done
    local binary=""
    for binary in "${required[@]}"; do
        if [[ ! -x "$binary" ]]; then
            echo "Error: Missing prebuilt binary: $binary" >&2
            echo "Build on the frontend using: ./build.sh all" >&2
            exit 1
        fi
    done
}

verify_required_binaries

read -r -a launcher_cmd <<< "$LAUNCHER"
if [[ ${#launcher_cmd[@]} -eq 0 ]]; then
    echo "Error: LAUNCHER must not be empty" >&2
    exit 1
fi

job_id="${PBS_JOBID:-manual_$(date +%Y%m%d_%H%M%S)}"
job_id="${job_id//[^A-Za-z0-9._-]/_}"
output_root="${OUT_DIR:-$HARMONY_ROOT/results/benchmark_run_${profile}_${job_id}}"
mkdir -p "$output_root"
nodefile_dir="$(mktemp -d "${TMPDIR:-/tmp}/harmony_${profile}.XXXXXX")"
trap 'rm -rf -- "$nodefile_dir"' EXIT
allocation_nodefile="$PBS_NODEFILE"

# Expected PBS slot distribution: 3+3+2 across the three permitted nodes,
# or 8 slots on a single local host (localhost, 127.0.0.1, or $(hostname -s)).
make_nodefile() {
    local mode="$1"
    local target="$2"
    local local_host=""
    local_host="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo localhost)"
    awk -v mode="$mode" -v local_host="$local_host" '
        {
            raw = $0
            sub(/\[.*/, "", raw)
            host = raw
            if (raw != "127.0.0.1") {
                sub(/\..*/, "", host)
            }
            if (NR == 1) {
                first_host = host
                is_local_uniform = (host == "localhost" || raw == "127.0.0.1" || host == local_host)
            } else if (host != first_host) {
                is_local_uniform = 0
            }
            if (host != "compute-0-2" && host != "compute-3-6" && host != "compute-1-0") {
                invalid = 1
            }
            counts[host]++
            lines[host, counts[host]] = $0
            all[NR] = $0
        }
        END {
            if (is_local_uniform && NR == 8) {
                if (mode == "2" || mode == "2-alt") {
                    print all[1]
                    print all[2]
                } else if (mode == "4") {
                    for (i = 1; i <= 4; i++) print all[i]
                } else if (mode == "8") {
                    for (i = 1; i <= 8; i++) print all[i]
                } else {
                    print "Error: unsupported nodefile mode: " mode > "/dev/stderr"
                    exit 1
                }
                exit 0
            }
            if (invalid || counts["compute-0-2"] != 3 ||
                counts["compute-3-6"] != 3 || counts["compute-1-0"] != 2) {
                print "Error: expected PBS slots 3+3+2 on compute-0-2, compute-3-6, compute-1-0" > "/dev/stderr"
                exit 1
            }
            if (mode == "2") {
                print lines["compute-0-2", 1]
                print lines["compute-3-6", 1]
            } else if (mode == "2-alt") {
                print lines["compute-0-2", 1]
                print lines["compute-1-0", 1]
            } else if (mode == "4") {
                print lines["compute-0-2", 1]
                print lines["compute-0-2", 2]
                print lines["compute-3-6", 1]
                print lines["compute-1-0", 1]
            } else if (mode == "8") {
                for (i = 1; i <= NR; i++) print all[i]
            } else {
                print "Error: unsupported nodefile mode: " mode > "/dev/stderr"
                exit 1
            }
        }
    ' "$allocation_nodefile" > "$target"
}

np2_nodefile="$nodefile_dir/nodefile.2"
np2_alt_nodefile="$nodefile_dir/nodefile.2-alt"
np4_nodefile="$nodefile_dir/nodefile.4"
np8_nodefile="$nodefile_dir/nodefile.8"
make_nodefile "2" "$np2_nodefile"
make_nodefile "8" "$np8_nodefile"

needs_compute_1_0=0
for np in "${validated_nps[@]}"; do
    case "$np" in
        4) make_nodefile "4" "$np4_nodefile"; needs_compute_1_0=1 ;;
        8) needs_compute_1_0=1 ;;
    esac
done
if [[ "$needs_compute_1_0" -eq 1 ]]; then
    make_nodefile "2-alt" "$np2_alt_nodefile"
fi

nodefile_for_np() {
    case "$1" in
        2) echo "$np2_nodefile" ;;
        4) echo "$np4_nodefile" ;;
        8) echo "$np8_nodefile" ;;
        *)
            echo "Error: BENCH_NPS supports only 2, 4, and 8" >&2
            exit 1
            ;;
    esac
}

# Detect whether OpenHPC prun honors an overridden PBS_NODEFILE.
# Some OpenPBS prun builds pass --hostfile /var/spool/pbs/aux/$PBS_JOBID directly.
use_mpiexec_hostfile=0
mpiexec_prefix_cmd=()
if [[ "$(basename "${launcher_cmd[0]}")" == "prun" ]]; then
    probe_out="$(PBS_NODEFILE="$np2_nodefile" "${launcher_cmd[@]}" bash -c 'echo __HARMONY_RANK__' 2>/dev/null || true)"
    observed_ranks="$(printf '%s\n' "$probe_out" | grep -c '^__HARMONY_RANK__$' || true)"
    if [[ "$observed_ranks" -gt 2 ]]; then
        mpiexec_bin=""
        if [[ -n "${MPI_DIR:-}" && -x "${MPI_DIR}/bin/mpiexec" ]]; then
            mpiexec_bin="${MPI_DIR}/bin/mpiexec"
            mpiexec_prefix_cmd=("$mpiexec_bin" "--prefix" "$MPI_DIR" "-x" "LD_LIBRARY_PATH")
        elif command -v mpiexec >/dev/null 2>&1; then
            mpiexec_bin="$(command -v mpiexec)"
            if "$mpiexec_bin" --version 2>&1 | grep -qi 'Open MPI'; then
                mpiexec_prefix_cmd=("$mpiexec_bin" "-x" "LD_LIBRARY_PATH")
            else
                mpiexec_prefix_cmd=("$mpiexec_bin")
            fi
        else
            echo "Error: prun ignored overridden PBS_NODEFILE (launched $observed_ranks ranks instead of 2) and mpiexec is not available" >&2
            exit 1
        fi
        echo "Warning: prun launched $observed_ranks ranks for a 2-rank PBS_NODEFILE; using ${mpiexec_prefix_cmd[*]} --hostfile" >&2
        use_mpiexec_hostfile=1
    fi
fi

launcher_for_subset() {
    local np="$1"
    local nodefile="$2"
    if [[ "$use_mpiexec_hostfile" -eq 1 && "$np" -ne 8 ]]; then
        printf '%s' "${mpiexec_prefix_cmd[*]} --hostfile $nodefile -np $np"
    elif [[ "$use_mpiexec_hostfile" -eq 0 ]]; then
        local -a tokens=()
        local -a rewritten=()
        local replaced=0
        local i=0
        read -r -a tokens <<< "$LAUNCHER"
        while [[ $i -lt ${#tokens[@]} ]]; do
            if [[ "$replaced" -eq 0 && ( "${tokens[$i]}" == "-np" || "${tokens[$i]}" == "-n" ) && $((i + 1)) -lt ${#tokens[@]} ]]; then
                rewritten+=("-np" "$np")
                i=$((i + 2))
                replaced=1
            else
                rewritten+=("${tokens[$i]}")
                i=$((i + 1))
            fi
        done
        if [[ "$replaced" -eq 1 ]]; then
            printf '%s' "${rewritten[*]}"
        else
            printf '%s' "$LAUNCHER"
        fi
    else
        printf '%s' "$LAUNCHER"
    fi
}

echo "=== Checking GPU/MIG visibility on the full allocation ==="
export PBS_NODEFILE="$np8_nodefile"
if ! run_mpi bash "$HARMONY_ROOT/scripts/pbs/rank_wrapper.sh" --check-gpus -- true < /dev/null; then
    echo "Error: GPU/MIG verification failed" >&2
    exit 1
fi

preflight_deadline=$((SECONDS + preflight_budget))
preflight_remaining() {
    local remaining=$((preflight_deadline - SECONDS))
    if [[ "$remaining" -lt 1 ]]; then
        echo "Error: preflight budget of ${preflight_budget}s exhausted before $1" >&2
        exit 1
    fi
    echo "$remaining"
}

run_preflight_pair() {
    local label="$1"
    local nodefile="$2"
    local topo_json="$3"
    local topo_stdout="$4"
    local pair_launcher=""
    local -a pair_cmd=()

    export PBS_NODEFILE="$nodefile"
    pair_launcher="$(launcher_for_subset 2 "$nodefile")"
    read -r -a pair_cmd <<< "$pair_launcher"

    local remaining
    remaining="$(preflight_remaining "topology probe ($label)")"
    echo "=== Preflight on -np 2 ($label, ${remaining}s left) ==="
    timeout "${remaining}s" "${pair_cmd[@]}" bash "$HARMONY_ROOT/scripts/pbs/rank_wrapper.sh" -- \
        "$bin_dir/topo_probe" --output-json "$topo_json" \
        > "$topo_stdout"
    python3 - "$topo_json" "$topo_stdout" <<'PY'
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
    remaining="$(preflight_remaining "asynchronous halo test ($label)")"
    timeout "${remaining}s" "${pair_cmd[@]}" bash "$HARMONY_ROOT/scripts/pbs/rank_wrapper.sh" -- \
        "$halo_bin" --require-gpu --timeout-seconds "$remaining"
}

run_preflight_pair "compute-0-2,compute-3-6" "$np2_nodefile" \
    "$output_root/topo_metrics_cluster.json" "$output_root/topo_probe.stdout"
if [[ "$needs_compute_1_0" -eq 1 ]]; then
    run_preflight_pair "compute-0-2,compute-1-0" "$np2_alt_nodefile" \
        "$output_root/topo_metrics_cluster_compute-1-0.json" "$output_root/topo_probe_compute-1-0.stdout"
fi

runner_args=(
    --bin-dir "$bin_dir"
    --examples-dir "$examples_dir"
    --test-bin-dir "$(dirname "$halo_bin")"
    --iterations "$iterations"
    --seeds "$seeds"
    --timeout "$bench_timeout"
    --stats-interval "$stats_interval"
    --skip-preflight
)
if [[ -n "${BENCH_ALGOS:-}" ]]; then
    runner_args+=(--algos "$BENCH_ALGOS")
fi
if [[ -n "${BENCH_REBALANCE_THRESHOLD:-}" ]]; then
    runner_args+=(--rebalance-threshold "$BENCH_REBALANCE_THRESHOLD")
fi

job_failed=0
for scale in "${validated_scales[@]}"; do
    scale_reps="$(repetitions_for_scale "$scale")"
    scale_n="$(problem_n_for_scale "$scale")"
    for np in "${validated_nps[@]}"; do
        active_nodefile="$(nodefile_for_np "$np")"
        export PBS_NODEFILE="$active_nodefile"
        np_launcher="$(launcher_for_subset "$np" "$active_nodefile")"
        run_out_dir="$output_root/np-$np/$scale"
        echo "=== Running $profile scale=$scale (reps=$scale_reps excluding warmup, n=$scale_n) with -np $np ==="

        args=("${runner_args[@]}")
        args+=(
            --launcher "$np_launcher"
            --scale "$scale"
            --n "$scale_n"
            --output-dir "$run_out_dir"
            --benchmarks "$benchmarks"
            --repetitions "$scale_reps"
        )
        if [[ -n "$policies" ]]; then
            args+=(--policies "$policies")
        fi

        runner_exit_code=0
        bash "$HARMONY_ROOT/benchmarks/run_super_matrix.sh" "${args[@]}" || runner_exit_code=$?
        analyzer_exit_code=0
        python3 "$HARMONY_ROOT/benchmarks/analyze_super_matrix.py" \
            --output-dir "$run_out_dir" \
            --iterations "$iterations" || analyzer_exit_code=$?

        if [[ "$runner_exit_code" -ne 0 || "$analyzer_exit_code" -ne 0 ]]; then
            echo "Error: scale=$scale -np $np failed (runner=$runner_exit_code, analyzer=$analyzer_exit_code)" >&2
            job_failed=1
        fi
    done
done

if [[ "$job_failed" -ne 0 ]]; then
    exit 1
fi
echo "=== $profile job completed successfully ==="
