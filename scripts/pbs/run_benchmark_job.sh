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

# Dynamic PBS slot validation and subset derivation from $PBS_NODEFILE.
# Optional environment overrides (via `qsub -v` or caller env):
#   EXPECTED_HOSTS   Comma/space-separated hosts expected in $PBS_NODEFILE
#                    (optional `:COUNT` suffix checks exact slot count per host).
#   PRIMARY_HOST     Host placed first for subset ordering and default pairs
#                    (default: first host appearing in $PBS_NODEFILE).
#   PREFLIGHT_PAIRS  Semicolon/space-separated host pairs (`hostA:hostB` or
#                    `hostA,hostB`; use `:` inside `qsub -v`) for preflight.
#                    Default: `(primary, second)` and, when -np 4 or 8 is
#                    requested on 3+ hosts, `(primary, host_k)` for each k>=3.
full_nodefile="$nodefile_dir/nodefile.full"
np2_nodefile="$nodefile_dir/nodefile.2"
np4_nodefile="$nodefile_dir/nodefile.4"
np8_nodefile="$nodefile_dir/nodefile.8"
preflight_manifest="$nodefile_dir/preflight_manifest.tsv"
local_host_name="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo localhost)"

python3 - "$allocation_nodefile" "$nodefile_dir" "$local_host_name" \
    "${validated_nps[*]}" "${EXPECTED_HOSTS:-}" "${PRIMARY_HOST:-}" "${PREFLIGHT_PAIRS:-}" <<'PY'
import os
import re
import sys
from collections import OrderedDict

alloc_path, out_dir, local_host_raw, nps_raw, expected_raw, primary_raw, pairs_raw = sys.argv[1:8]


def norm_host(value: str) -> str:
    raw = value.strip()
    raw = re.sub(r"\[.*$", "", raw)
    if raw != "127.0.0.1":
        raw = raw.split(".", 1)[0]
    return raw


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", value)


def fail(msg: str) -> None:
    sys.stderr.write(f"Error: {msg}\n")
    sys.exit(1)


with open(alloc_path, encoding="utf-8") as fh:
    all_lines = [line.strip() for line in fh if line.strip()]

if not all_lines:
    fail(f"PBS_NODEFILE is empty: {alloc_path}")

slots_by_host: "OrderedDict[str, list[str]]" = OrderedDict()
for line in all_lines:
    h = norm_host(line)
    slots_by_host.setdefault(h, []).append(line)

local_host = norm_host(local_host_raw)
host_list = list(slots_by_host.keys())
is_local_uniform = len(host_list) == 1 and host_list[0] in ("localhost", "127.0.0.1", local_host)

requested_nps = [int(tok) for tok in nps_raw.split() if tok]
max_np = max(requested_nps) if requested_nps else 2
if len(all_lines) < max_np:
    fail(
        f"expected at least {max_np} PBS slots for BENCH_NPS='{nps_raw}', "
        f"got {len(all_lines)} across hosts {host_list}"
    )

# Optional EXPECTED_HOSTS validation (set equality + optional :COUNT per host).
expected_hosts: "OrderedDict[str, int | None]" = OrderedDict()
if expected_raw.strip():
    for tok in re.split(r"[\s,]+", expected_raw.strip()):
        if not tok:
            continue
        if ":" in tok:
            h_part, c_part = tok.split(":", 1)
            h_norm = norm_host(h_part)
            if not h_norm or not re.fullmatch(r"[1-9][0-9]*", c_part):
                fail(f"invalid EXPECTED_HOSTS entry '{tok}' (expected host or host:count)")
            expected_count = int(c_part)
        else:
            h_norm = norm_host(tok)
            if not h_norm:
                fail(f"invalid EXPECTED_HOSTS entry '{tok}'")
            expected_count = None
        if h_norm in expected_hosts:
            fail(f"duplicate host '{h_norm}' in EXPECTED_HOSTS")
        expected_hosts[h_norm] = expected_count

    expected_set = set(expected_hosts.keys())
    observed_set = set(host_list)
    if expected_set != observed_set:
        observed_summary = ", ".join(f"{h}:{len(slots_by_host[h])}" for h in host_list)
        expected_summary = ", ".join(
            f"{h}:{c}" if c is not None else h for h, c in expected_hosts.items()
        )
        fail(
            f"PBS allocation hosts mismatch (expected [{expected_summary}], "
            f"got [{observed_summary}])"
        )
    for h, c in expected_hosts.items():
        if c is not None and len(slots_by_host[h]) != c:
            fail(
                f"PBS slot count mismatch for host '{h}' "
                f"(expected {c}, got {len(slots_by_host[h])})"
            )
elif not is_local_uniform and len(host_list) < 2:
    observed_summary = ", ".join(f"{h}:{len(slots_by_host[h])}" for h in host_list)
    fail(
        f"expected at least 2 distinct hosts in non-local PBS allocation (got [{observed_summary}]); "
        "pass EXPECTED_HOSTS=<host> to allow a single non-local host"
    )

# Optional PRIMARY_HOST ordering.
if primary_raw.strip():
    primary_host = norm_host(primary_raw)
    if primary_host not in slots_by_host:
        fail(f"PRIMARY_HOST '{primary_host}' not found in PBS allocation hosts {host_list}")
    ordered_hosts = [primary_host] + [h for h in host_list if h != primary_host]
else:
    ordered_hosts = list(host_list)


def write_lines(path: str, lines: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as out:
        for line in lines:
            out.write(line + "\n")


def select_round_robin(count: int) -> list[str]:
    picked: list[str] = []
    round_idx = 0
    while len(picked) < count:
        added = False
        for h in ordered_hosts:
            host_slots = slots_by_host[h]
            if round_idx < len(host_slots):
                picked.append(host_slots[round_idx])
                added = True
                if len(picked) == count:
                    break
        if not added:
            break
        round_idx += 1
    if len(picked) < count:
        fail(f"could not select {count} slots from PBS allocation (only {len(picked)} available)")
    return picked


def select_pair(h1: str, h2: str) -> list[str]:
    if h1 not in slots_by_host:
        fail(f"preflight host '{h1}' not found in PBS allocation hosts {host_list}")
    if h2 not in slots_by_host:
        fail(f"preflight host '{h2}' not found in PBS allocation hosts {host_list}")
    if h1 == h2:
        if len(slots_by_host[h1]) < 2:
            fail(f"preflight pair '{h1},{h2}' requires at least 2 slots on '{h1}'")
        return [slots_by_host[h1][0], slots_by_host[h1][1]]
    return [slots_by_host[h1][0], slots_by_host[h2][0]]


# Full allocation for --check-gpus across every allocated slot.
write_lines(os.path.join(out_dir, "nodefile.full"), all_lines)

# Always prepare nodefile.2 for subset/prun probing when >= 2 slots exist.
if len(all_lines) >= 2:
    write_lines(os.path.join(out_dir, "nodefile.2"), select_round_robin(2))
for np in requested_nps:
    if np == 2:
        continue
    if np == len(all_lines):
        write_lines(os.path.join(out_dir, f"nodefile.{np}"), all_lines)
    else:
        write_lines(os.path.join(out_dir, f"nodefile.{np}"), select_round_robin(np))

# Build preflight pair manifest.
preflight_entries: list[tuple[str, str, str, str]] = []
if pairs_raw.strip():
    raw_pairs = [p.strip() for p in re.split(r"[\s;]+", pairs_raw.strip()) if p.strip()]
    for idx, pair_tok in enumerate(raw_pairs):
        sep = ":" if ":" in pair_tok else ","
        parts = [p.strip() for p in pair_tok.split(sep)]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            fail(f"invalid PREFLIGHT_PAIRS entry '{pair_tok}' (expected hostA:hostB or hostA,hostB)")
        ha, hb = norm_host(parts[0]), norm_host(parts[1])
        pair_lines = select_pair(ha, hb)
        pair_path = os.path.join(out_dir, f"nodefile.preflight.{idx}")
        write_lines(pair_path, pair_lines)
        if idx == 0:
            json_name = "topo_metrics_cluster.json"
            stdout_name = "topo_probe.stdout"
        else:
            tag = f"{safe_name(ha)}_{safe_name(hb)}"
            json_name = f"topo_metrics_cluster_{tag}.json"
            stdout_name = f"topo_probe_{tag}.stdout"
        preflight_entries.append((f"{ha},{hb}", pair_path, json_name, stdout_name))
else:
    if is_local_uniform:
        pair_lines = select_pair(ordered_hosts[0], ordered_hosts[0])
        pair_path = os.path.join(out_dir, "nodefile.preflight.0")
        write_lines(pair_path, pair_lines)
        preflight_entries.append(
            (f"{ordered_hosts[0]},{ordered_hosts[0]}", pair_path, "topo_metrics_cluster.json", "topo_probe.stdout")
        )
    elif len(ordered_hosts) == 1:
        # Single non-local host explicitly allowed via EXPECTED_HOSTS.
        pair_lines = select_pair(ordered_hosts[0], ordered_hosts[0])
        pair_path = os.path.join(out_dir, "nodefile.preflight.0")
        write_lines(pair_path, pair_lines)
        preflight_entries.append(
            (f"{ordered_hosts[0]},{ordered_hosts[0]}", pair_path, "topo_metrics_cluster.json", "topo_probe.stdout")
        )
    else:
        primary, secondary = ordered_hosts[0], ordered_hosts[1]
        pair_path = os.path.join(out_dir, "nodefile.preflight.0")
        write_lines(pair_path, select_pair(primary, secondary))
        preflight_entries.append(
            (f"{primary},{secondary}", pair_path, "topo_metrics_cluster.json", "topo_probe.stdout")
        )
        if any(np in (4, 8) for np in requested_nps):
            for idx, extra_host in enumerate(ordered_hosts[2:], start=1):
                epath = os.path.join(out_dir, f"nodefile.preflight.{idx}")
                write_lines(epath, select_pair(primary, extra_host))
                tag = safe_name(extra_host)
                preflight_entries.append(
                    (
                        f"{primary},{extra_host}",
                        epath,
                        f"topo_metrics_cluster_{tag}.json",
                        f"topo_probe_{tag}.stdout",
                    )
                )

with open(os.path.join(out_dir, "preflight_manifest.tsv"), "w", encoding="utf-8") as mf:
    for label, ppath, jname, sname in preflight_entries:
        mf.write(f"{label}\t{ppath}\t{jname}\t{sname}\n")
PY

allocation_slots="$(wc -l < "$full_nodefile")"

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
    if [[ "$use_mpiexec_hostfile" -eq 1 && "$np" -ne "$allocation_slots" ]]; then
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
export PBS_NODEFILE="$full_nodefile"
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

while IFS=$'\t' read -r pair_label pair_nodefile pair_json pair_stdout; do
    [[ -n "$pair_label" ]] || continue
    run_preflight_pair "$pair_label" "$pair_nodefile" \
        "$output_root/$pair_json" "$output_root/$pair_stdout"
done < "$preflight_manifest"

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
