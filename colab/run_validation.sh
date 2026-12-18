#!/usr/bin/env bash
# ==============================================================================
# HARMONY Pre-Cluster Validation: Functional Tests and Fast Benchmarks
# Three-phase validation runner for single-node Google Colab GPU environments.
# ==============================================================================
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "${script_dir}/.." && pwd)"

BIN_DIR="${BIN_DIR:-${COLAB_BIN_DIR:-${root_dir}/bin}}"
TEST_BIN_DIR="${TEST_BIN_DIR:-}"
RUNS_DIR="${RUNS_DIR:-${root_dir}/runs/colab_$(date +%Y%m%d_%H%M%S)}"
MPI_LAUNCHER="${MPI_LAUNCHER:-mpirun}"
BENCH_STEPS="${BENCH_STEPS:-20}"
BENCH_INTERVAL="${BENCH_INTERVAL:-5}"
BENCH_N="${BENCH_N:-50000}"
BENCH_DEVICE="${BENCH_DEVICE:-}"
TELEMETRY_PROBE_SCRIPT="${TELEMETRY_PROBE_SCRIPT:-${root_dir}/benchmarks/telemetry_probe.sh}"
TELEMETRY_INTERVAL_S="${TELEMETRY_INTERVAL_S:-1}"

dry_run=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            dry_run=1
            shift
            ;;
        --bin-dir)
            BIN_DIR="$2"
            shift 2
            ;;
        --test-bin-dir)
            TEST_BIN_DIR="$2"
            shift 2
            ;;
        --runs-dir)
            RUNS_DIR="$2"
            shift 2
            ;;
        --steps|--iterations)
            BENCH_STEPS="$2"
            shift 2
            ;;
        --interval|--balance-interval)
            BENCH_INTERVAL="$2"
            shift 2
            ;;
        --n)
            BENCH_N="$2"
            shift 2
            ;;
        --device)
            BENCH_DEVICE="$2"
            shift 2
            ;;
        --launcher)
            MPI_LAUNCHER="$2"
            shift 2
            ;;
        -h|--help)
            cat << 'EOF'
Usage: colab/run_validation.sh [OPTIONS]

Pre-Cluster Validation runner for functional checks and fast benchmarks in Google Colab.

Options:
  --bin-dir <DIR>       Directory containing benchmark binaries (default: bin/)
  --test-bin-dir <DIR>  Directory containing test binaries (default: tests/bin/)
  --runs-dir <DIR>      Directory to store logs and status (default: runs/colab_<timestamp>)
  --iterations <N>      Number of iterations for fast benchmarks (default: 20)
  --steps <N>           Alias for --iterations
  --balance-interval <N> Rebalance interval for fast benchmarks (default: 5)
  --interval <N>        Alias for --balance-interval
  --n <N>               Problem size N for fast benchmarks (default: 50000)
  --device <MODE>       Optional device mode override (auto|gpu|cpu|all|sim)
  --launcher <CMD>      MPI launcher command (default: mpirun)
  --dry-run             Display planned execution stages without executing binaries
  -h, --help            Show this help message and exit
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "${COLAB_VALIDATION_DRY_RUN:-0}" == "1" || "${DRY_RUN:-0}" == "1" ]]; then
    dry_run=1
fi

export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

resolve_test_bin() {
    local name="$1"
    if [[ -n "${TEST_BIN_DIR}" ]]; then
        echo "${TEST_BIN_DIR}/${name}"
    elif [[ -x "${BIN_DIR}/${name}" ]]; then
        echo "${BIN_DIR}/${name}"
    else
        echo "${root_dir}/tests/bin/${name}"
    fi
}

if [[ "${dry_run}" -eq 1 ]]; then
    echo "=== [DRY-RUN] HARMONY Pre-Cluster Validation Plan ==="
    echo "Binary Directory:      ${BIN_DIR}"
    echo "Test Binary Directory: ${TEST_BIN_DIR:-${root_dir}/tests/bin}"
    echo "Run Directory:         ${RUNS_DIR}"
    echo "Launcher:              ${MPI_LAUNCHER} (with --allow-run-as-root --oversubscribe)"
    echo "Benchmark Specs:       N=${BENCH_N}, iterations=${BENCH_STEPS}, balance-interval=${BENCH_INTERVAL}"
    echo ""
    echo "[DRY-RUN] Phase 1: Unit Tests"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_topo_metrics)"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_algorithms)"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_numa_cost)"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_contention_power)"
    echo "  - ${MPI_LAUNCHER} -np 2 $(resolve_test_bin test_hierarchical)"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_0_elements)"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_benchmarks)"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_hierarchical_1gpu)"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_runtime_simulated)"
    echo ""
    echo "[DRY-RUN] Phase 2: OpenCL Halo Integration"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_async_halo_opencl) --require-gpu"
    echo "  - ${MPI_LAUNCHER} -np 2 $(resolve_test_bin test_async_halo_opencl) --require-gpu"
    echo ""
    echo "[DRY-RUN] Probe Integration"
    echo "  - ${MPI_LAUNCHER} -np 1 ${BIN_DIR}/topo_probe --synthetic --output-json ${RUNS_DIR}/topo_probe_synthetic_np1.json"
    echo "  - ${MPI_LAUNCHER} -np 1 $(resolve_test_bin test_probe_runtime_integration) ${RUNS_DIR}/topo_probe_synthetic_np1.json"
    echo "  - ${MPI_LAUNCHER} -np 2 ${BIN_DIR}/topo_probe --synthetic --output-json ${RUNS_DIR}/topo_probe_synthetic_np2.json"
    echo "  - ${MPI_LAUNCHER} -np 2 $(resolve_test_bin test_probe_runtime_integration) ${RUNS_DIR}/topo_probe_synthetic_np2.json"
    echo ""
    echo "[DRY-RUN] Phase 3: Fast Benchmarks"
    echo "  - Background telemetry: ${TELEMETRY_PROBE_SCRIPT} -> ${RUNS_DIR}/hardware_telemetry.log (interval=${TELEMETRY_INTERVAL_S}s)"
    echo "  - ${MPI_LAUNCHER} -np 2 ${BIN_DIR}/kneighbor --n ${BENCH_N} --iterations ${BENCH_STEPS} --balance-interval ${BENCH_INTERVAL} --balance-algo erad"
    echo "  - ${MPI_LAUNCHER} -np 2 ${BIN_DIR}/kneighbor --n ${BENCH_N} --iterations ${BENCH_STEPS} --balance-interval ${BENCH_INTERVAL} --balance-algo hwtopolb"
    echo "  - ${MPI_LAUNCHER} -np 2 ${BIN_DIR}/leanmd --n ${BENCH_N} --iterations ${BENCH_STEPS} --balance-interval ${BENCH_INTERVAL} --balance-algo erad"
    echo "  - ${MPI_LAUNCHER} -np 2 ${BIN_DIR}/leanmd --n ${BENCH_N} --iterations ${BENCH_STEPS} --balance-interval ${BENCH_INTERVAL} --balance-algo hwtopolb"
    echo "=== [DRY-RUN] Validation plan displayed successfully ==="
    exit 0
fi

# Verify required binaries exist and are executable
for bin_path in \
    "$(resolve_test_bin test_topo_metrics)" \
    "$(resolve_test_bin test_algorithms)" \
    "$(resolve_test_bin test_numa_cost)" \
    "$(resolve_test_bin test_contention_power)" \
    "$(resolve_test_bin test_hierarchical)" \
    "$(resolve_test_bin test_0_elements)" \
    "$(resolve_test_bin test_benchmarks)" \
    "$(resolve_test_bin test_hierarchical_1gpu)" \
    "$(resolve_test_bin test_runtime_simulated)" \
    "$(resolve_test_bin test_probe_runtime_integration)" \
    "$(resolve_test_bin test_async_halo_opencl)" \
    "${BIN_DIR}/topo_probe" \
    "${BIN_DIR}/kneighbor" \
    "${BIN_DIR}/leanmd"; do
    if [[ ! -x "${bin_path}" ]]; then
        echo "ERROR: Missing required binary: ${bin_path}" >&2
        echo "Please compile all targets first using 'bash colab/build.sh'." >&2
        exit 1
    fi
done

mkdir -p "${RUNS_DIR}"

phase1_status="PENDING"
topo_status="PENDING"
algo_status="PENDING"
numa_status="PENDING"
contention_status="PENDING"
hierarchical_status="PENDING"
zero_elements_status="PENDING"
benchmarks_status="PENDING"
hierarchical_1gpu_status="PENDING"
runtime_simulated_status="PENDING"

phase2_status="PENDING"
halo_np1_status="PENDING"
halo_np2_status="PENDING"

probe_integration_status="PENDING"
topo_probe_np1_status="PENDING"
probe_integ_np1_status="PENDING"
topo_probe_np2_status="PENDING"
probe_integ_np2_status="PENDING"

phase3_status="PENDING"
kneighbor_erad_status="PENDING"
kneighbor_hwtopolb_status="PENDING"
leanmd_erad_status="PENDING"
leanmd_hwtopolb_status="PENDING"

TELEMETRY_PID=""
TELEMETRY_LOG_FILE=""
TELEMETRY_SAMPLE_COUNT=0
TELEMETRY_THROTTLING_DETECTED="false"
TELEMETRY_THROTTLE_REASONS_JSON="[]"
TELEMETRY_WARNING=""

write_status_json() {
    local current_status="$1"
    local status_file="${RUNS_DIR}/colab_status.json"
    TELEMETRY_LOG_FILE="${TELEMETRY_LOG_FILE}" \
    TELEMETRY_SAMPLE_COUNT="${TELEMETRY_SAMPLE_COUNT}" \
    TELEMETRY_THROTTLING_DETECTED="${TELEMETRY_THROTTLING_DETECTED}" \
    TELEMETRY_THROTTLE_REASONS_JSON="${TELEMETRY_THROTTLE_REASONS_JSON}" \
    TELEMETRY_WARNING="${TELEMETRY_WARNING}" \
    COLAB_TEST_0_ELEMENTS_STATUS="$zero_elements_status" \
    COLAB_TEST_BENCHMARKS_STATUS="$benchmarks_status" \
    COLAB_TEST_HIERARCHICAL_1GPU_STATUS="$hierarchical_1gpu_status" \
    COLAB_TEST_RUNTIME_SIMULATED_STATUS="$runtime_simulated_status" \
    COLAB_PROBE_INTEGRATION_STATUS="$probe_integration_status" \
    COLAB_TOPO_PROBE_NP1_STATUS="$topo_probe_np1_status" \
    COLAB_PROBE_INTEG_NP1_STATUS="$probe_integ_np1_status" \
    COLAB_TOPO_PROBE_NP2_STATUS="$topo_probe_np2_status" \
    COLAB_PROBE_INTEG_NP2_STATUS="$probe_integ_np2_status" \
    python3 - "$current_status" \
        "$phase1_status" "$topo_status" "$algo_status" "$numa_status" "$contention_status" "$hierarchical_status" \
        "$phase2_status" "$halo_np1_status" "$halo_np2_status" \
        "$phase3_status" "$kneighbor_erad_status" "$kneighbor_hwtopolb_status" "$leanmd_erad_status" "$leanmd_hwtopolb_status" \
        "${RUNS_DIR}" "$(date -Iseconds 2>/dev/null || date)" "${status_file}" <<'PY'
import json
import os
import sys

throttle_reasons = json.loads(os.environ.get("TELEMETRY_THROTTLE_REASONS_JSON", "[]") or "[]")
warning_raw = os.environ.get("TELEMETRY_WARNING", "")

data = {
    "status": sys.argv[1],
    "phases": {
        "phase1_unit_tests": {
            "status": sys.argv[2],
            "test_topo_metrics": sys.argv[3],
            "test_algorithms": sys.argv[4],
            "test_numa_cost": sys.argv[5],
            "test_contention_power": sys.argv[6],
            "test_hierarchical": sys.argv[7],
            "test_0_elements": os.environ["COLAB_TEST_0_ELEMENTS_STATUS"],
            "test_benchmarks": os.environ["COLAB_TEST_BENCHMARKS_STATUS"],
            "test_hierarchical_1gpu": os.environ["COLAB_TEST_HIERARCHICAL_1GPU_STATUS"],
            "test_runtime_simulated": os.environ["COLAB_TEST_RUNTIME_SIMULATED_STATUS"],
        },
        "phase2_halo_integration": {
            "status": sys.argv[8],
            "test_async_halo_opencl_np1": sys.argv[9],
            "test_async_halo_opencl_np2": sys.argv[10],
        },
        "probe_integration": {
            "status": os.environ["COLAB_PROBE_INTEGRATION_STATUS"],
            "topo_probe_synthetic_np1": os.environ["COLAB_TOPO_PROBE_NP1_STATUS"],
            "test_probe_runtime_integration_np1": os.environ["COLAB_PROBE_INTEG_NP1_STATUS"],
            "topo_probe_synthetic_np2": os.environ["COLAB_TOPO_PROBE_NP2_STATUS"],
            "test_probe_runtime_integration_np2": os.environ["COLAB_PROBE_INTEG_NP2_STATUS"],
        },
        "phase3_fast_benchmarks": {
            "status": sys.argv[11],
            "kneighbor_erad": sys.argv[12],
            "kneighbor_hwtopolb": sys.argv[13],
            "leanmd_erad": sys.argv[14],
            "leanmd_hwtopolb": sys.argv[15],
        },
    },
    "telemetry": {
        "log_file": os.environ.get("TELEMETRY_LOG_FILE", "") or None,
        "sample_count": int(os.environ.get("TELEMETRY_SAMPLE_COUNT", "0") or "0"),
        "throttling_detected": os.environ.get("TELEMETRY_THROTTLING_DETECTED", "false").lower() == "true",
        "throttle_reasons": throttle_reasons,
        "warning": warning_raw if warning_raw else None,
    },
    "run_dir": sys.argv[16],
    "timestamp": sys.argv[17],
}
with open(sys.argv[18], "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
PY
}

start_telemetry_sampler() {
    local telemetry_log="${RUNS_DIR}/hardware_telemetry.log"
    local probe_script="${TELEMETRY_PROBE_SCRIPT}"
    local interval="${TELEMETRY_INTERVAL_S}"

    TELEMETRY_LOG_FILE="${telemetry_log}"
    : > "${telemetry_log}"

    if [[ ! -f "${probe_script}" ]]; then
        echo "# [telemetry-unavailable] reason=probe_script_missing path=${probe_script}" >> "${telemetry_log}"
        return 0
    fi

    (
        child_pid=""
        cleanup_sampler() {
            if [[ -n "${child_pid}" ]]; then
                kill_process_tree "${child_pid}"
            fi
            exit 0
        }
        trap cleanup_sampler TERM INT HUP

        while true; do
            local now
            now="$(date -u +"%Y-%m-%d %H:%M:%S" 2>/dev/null || date +"%Y-%m-%d %H:%M:%S")"
            echo "# [telemetry] phase=phase3 timestamp=${now}" >> "${telemetry_log}"
            bash "${probe_script}" >> "${telemetry_log}" 2>&1 &
            child_pid=$!
            wait "${child_pid}" 2>/dev/null || true
            child_pid=""

            sleep "${interval}" &
            child_pid=$!
            wait "${child_pid}" 2>/dev/null || break
            child_pid=""
        done
    ) >/dev/null 2>&1 &
    TELEMETRY_PID=$!
}

kill_process_tree() {
    local root_pid="$1"
    [[ -n "${root_pid}" ]] || return 0
    local descendants=""
    if command -v ps >/dev/null 2>&1; then
        descendants="$(python3 - "${root_pid}" <<'PY' 2>/dev/null || true
import subprocess
import sys

root = int(sys.argv[1])
out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True)
children = {}
for line in out.splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        pid, ppid = int(parts[0]), int(parts[1])
        children.setdefault(ppid, []).append(pid)

stack = list(children.get(root, []))
desc = []
while stack:
    pid = stack.pop()
    desc.append(str(pid))
    stack.extend(children.get(pid, []))
print(" ".join(reversed(desc)))
PY
)"
    fi
    if [[ -n "${descendants}" ]]; then
        kill -TERM ${descendants} 2>/dev/null || true
    fi
    kill -TERM "${root_pid}" 2>/dev/null || true
}

stop_telemetry_sampler() {
    local wait_first_sample="${1:-0}"
    if [[ -z "${TELEMETRY_PID:-}" ]]; then
        return 0
    fi

    if [[ "${wait_first_sample}" == "1" && -n "${TELEMETRY_LOG_FILE:-}" && -f "${TELEMETRY_LOG_FILE}" ]]; then
        local waited=0
        while [[ $waited -lt 10 ]] && kill -0 "${TELEMETRY_PID}" 2>/dev/null; do
            if grep -qvE '^(#|$)' "${TELEMETRY_LOG_FILE}" 2>/dev/null; then
                break
            fi
            sleep 0.05
            waited=$((waited + 1))
        done
    fi

    kill_process_tree "${TELEMETRY_PID}"
    wait "${TELEMETRY_PID}" 2>/dev/null || true
    TELEMETRY_PID=""
}

inspect_telemetry_throttling() {
    local telemetry_log="${TELEMETRY_LOG_FILE:-${RUNS_DIR}/hardware_telemetry.log}"
    if [[ ! -f "${telemetry_log}" ]]; then
        TELEMETRY_SAMPLE_COUNT=0
        TELEMETRY_THROTTLING_DETECTED="false"
        TELEMETRY_THROTTLE_REASONS_JSON="[]"
        TELEMETRY_WARNING=""
        return 0
    fi

    local parsed
    parsed="$(python3 - "${telemetry_log}" <<'PY'
import json
import re
import sys

log_path = sys.argv[1]
benign_tokens = {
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

sample_count = 0
active_reasons = []
seen = set()

with open(log_path, encoding="utf-8", errors="replace") as f:
    for raw_line in f:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 10 and parts[1].isdigit():
            gpu_name = parts[3]
            throttle_raw = ", ".join(parts[9:]).strip()
        elif len(parts) >= 8:
            gpu_name = parts[1]
            throttle_raw = ", ".join(parts[7:]).strip()
        else:
            continue

        if gpu_name.lower() == "placeholder" or throttle_raw.startswith("[N/A]"):
            continue

        sample_count += 1
        for token in re.split(r"[,|]+", throttle_raw):
            tok = token.strip()
            if not tok:
                continue
            if re.match(r"^0x[0-9a-fA-F]+$", tok):
                mask = int(tok, 16)
                if (mask & ~0x1) != 0 and tok not in seen:
                    seen.add(tok)
                    active_reasons.append(tok)
            elif tok.lower() not in benign_tokens and tok not in seen:
                seen.add(tok)
                active_reasons.append(tok)

throttled = len(active_reasons) > 0
warning = (
    f"WARNING: Active GPU clock throttling detected during Phase 3: {', '.join(active_reasons)}"
    if throttled
    else ""
)
print(sample_count)
print("true" if throttled else "false")
print(json.dumps(active_reasons))
print(warning)
PY
)"

    local lines=()
    mapfile -t lines <<< "${parsed}"
    TELEMETRY_SAMPLE_COUNT="${lines[0]:-0}"
    TELEMETRY_THROTTLING_DETECTED="${lines[1]:-false}"
    TELEMETRY_THROTTLE_REASONS_JSON="${lines[2]:-[]}"
    TELEMETRY_WARNING="${lines[3]:-}"
}

cleanup_on_error() {
    stop_telemetry_sampler 0
    inspect_telemetry_throttling
    write_status_json "FAIL"
    echo "" >&2
    echo "=== [Pre-Cluster Validation] FAILED: Execution aborted due to an error ===" >&2
    if [[ -n "${TELEMETRY_WARNING}" ]]; then
        echo "${TELEMETRY_WARNING}" >&2
    fi
}
cleanup_on_exit() {
    stop_telemetry_sampler 0
}
trap cleanup_on_error ERR
trap cleanup_on_exit EXIT
trap 'stop_telemetry_sampler 0; exit 130' INT
trap 'stop_telemetry_sampler 0; exit 143' TERM

run_unit_test() {
    local test_name="$1"
    local ranks="$2"
    local status_var="$3"
    local test_bin
    test_bin="$(resolve_test_bin "${test_name}")"
    local log_file="${RUNS_DIR}/${test_name}.log"
    local rc=0

    echo "--> Executing ${test_name} (-np ${ranks})..."
    ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np "${ranks}" "${test_bin}" > "${log_file}" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then
        printf -v "${status_var}" '%s' "PASS"
        echo "    PASS: ${test_name}"
    else
        printf -v "${status_var}" '%s' "FAIL"
        phase1_status="FAIL"
        echo "    FAIL: ${test_name} failed (see ${log_file})" >&2
        cat "${log_file}" >&2
        cleanup_on_error
        exit 1
    fi
}

run_halo_check() {
    local ranks="$1"
    local status_var="$2"
    local halo_bin
    halo_bin="$(resolve_test_bin "test_async_halo_opencl")"
    local log_file="${RUNS_DIR}/test_async_halo_opencl_np${ranks}.log"
    local rc=0

    echo "--> Executing test_async_halo_opencl --require-gpu (-np ${ranks})..."
    ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np "${ranks}" "${halo_bin}" --require-gpu > "${log_file}" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then
        printf -v "${status_var}" '%s' "PASS"
        echo "    PASS: test_async_halo_opencl --require-gpu (-np ${ranks})"
    else
        printf -v "${status_var}" '%s' "FAIL"
        phase2_status="FAIL"
        if [[ $rc -eq 77 ]]; then
            echo "    FAIL: test_async_halo_opencl --require-gpu (-np ${ranks}) exited with code 77 (SKIP rejected in fail-closed GPU mode)" >&2
        else
            echo "    FAIL: test_async_halo_opencl --require-gpu (-np ${ranks}) exited with code ${rc}" >&2
        fi
        cat "${log_file}" >&2
        cleanup_on_error
        exit "${rc}"
    fi
}

run_probe_integration() {
    local ranks="$1"
    local probe_status_var="$2"
    local integ_status_var="$3"
    local probe_bin="${BIN_DIR}/topo_probe"
    local integ_bin
    integ_bin="$(resolve_test_bin "test_probe_runtime_integration")"
    local probe_json="${RUNS_DIR}/topo_probe_synthetic_np${ranks}.json"
    local probe_log="${RUNS_DIR}/topo_probe_synthetic_np${ranks}.log"
    local integ_log="${RUNS_DIR}/test_probe_runtime_integration_np${ranks}.log"
    local rc=0

    rm -f "${probe_json}"
    echo "--> Executing topo_probe --synthetic (-np ${ranks})..."
    ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np "${ranks}" "${probe_bin}" --synthetic --output-json "${probe_json}" > "${probe_log}" 2>&1 || rc=$?
    if [[ $rc -ne 0 ]] || [[ ! -s "${probe_json}" ]]; then
        printf -v "${probe_status_var}" '%s' "FAIL"
        probe_integration_status="FAIL"
        if [[ $rc -ne 0 ]]; then
            echo "    FAIL: topo_probe --synthetic (-np ${ranks}) exited with code ${rc}" >&2
        else
            echo "    FAIL: topo_probe --synthetic (-np ${ranks}) did not emit non-empty JSON: ${probe_json}" >&2
        fi
        cat "${probe_log}" >&2
        cleanup_on_error
        [[ $rc -ne 0 ]] && exit "${rc}" || exit 1
    fi
    printf -v "${probe_status_var}" '%s' "PASS"
    echo "    PASS: topo_probe --synthetic (-np ${ranks})"

    rc=0
    echo "--> Executing test_probe_runtime_integration (-np ${ranks})..."
    ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np "${ranks}" "${integ_bin}" "${probe_json}" > "${integ_log}" 2>&1 || rc=$?
    if [[ $rc -ne 0 ]]; then
        printf -v "${integ_status_var}" '%s' "FAIL"
        probe_integration_status="FAIL"
        echo "    FAIL: test_probe_runtime_integration (-np ${ranks}) exited with code ${rc}" >&2
        cat "${integ_log}" >&2
        cleanup_on_error
        exit "${rc}"
    fi
    printf -v "${integ_status_var}" '%s' "PASS"
    echo "    PASS: test_probe_runtime_integration (-np ${ranks})"
}

run_benchmark_case() {
    local bench="$1"
    local algo_lower="$2"
    local status_var="$3"
    local bench_log="${RUNS_DIR}/${bench}_${algo_lower}.log"
    local bench_csv="${RUNS_DIR}/${bench}_${algo_lower}.csv"
    local bench_report_csv="${RUNS_DIR}/${bench}_${algo_lower}_report.csv"
    local bench_rc=0

    local cmd=(
        ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np 2
        "${BIN_DIR}/${bench}"
        --n "${BENCH_N}"
        --iterations "${BENCH_STEPS}"
        --balance-interval "${BENCH_INTERVAL}"
        --balance-algo "${algo_lower}"
        --output-csv "${bench_csv}"
        --report-csv "${bench_report_csv}"
    )
    if [[ -n "${BENCH_DEVICE}" ]]; then
        cmd+=(--device "${BENCH_DEVICE}")
    fi

    rm -f "${bench_csv}" "${bench_report_csv}"

    echo "--> Running ${bench} with 2 ranks (algo=${algo_lower}, N=${BENCH_N}, iterations=${BENCH_STEPS})..."
    "${cmd[@]}" > "${bench_log}" 2>&1 || bench_rc=$?

    if [[ $bench_rc -ne 0 ]] || grep -qi "verification failed" "${bench_log}"; then
        printf -v "${status_var}" '%s' "FAIL"
        phase3_status="FAIL"
        if [[ $bench_rc -ne 0 ]]; then
            echo "    FAIL: ${bench} (${algo_lower}) exited with non-zero code ${bench_rc}" >&2
        else
            echo "    FAIL: ${bench} (${algo_lower}) verification failed or non-finite output detected!" >&2
        fi
        cat "${bench_log}" >&2
        cleanup_on_error
        exit 1
    fi

    local csv_spec csv_flag csv_path
    for csv_spec in "--output-csv:${bench_csv}" "--report-csv:${bench_report_csv}"; do
        csv_flag="${csv_spec%%:*}"
        csv_path="${csv_spec#*:}"
        if [[ ! -s "${csv_path}" ]]; then
            printf -v "${status_var}" '%s' "FAIL"
            phase3_status="FAIL"
            echo "    FAIL: ${bench} (${algo_lower}) missing or empty ${csv_flag} artifact: ${csv_path}" >&2
            cat "${bench_log}" >&2
            cleanup_on_error
            exit 1
        fi
    done

    printf -v "${status_var}" '%s' "PASS"
    echo "    PASS: ${bench} (${algo_lower}) completed and verified finite"
}

echo "=== [Pre-Cluster Validation] Phase 1: Unit Tests (R1-R5) ==="
run_unit_test "test_topo_metrics" 1 "topo_status"
run_unit_test "test_algorithms" 1 "algo_status"
run_unit_test "test_numa_cost" 1 "numa_status"
run_unit_test "test_contention_power" 1 "contention_status"
run_unit_test "test_hierarchical" 2 "hierarchical_status"
run_unit_test "test_0_elements" 1 "zero_elements_status"
run_unit_test "test_benchmarks" 1 "benchmarks_status"
run_unit_test "test_hierarchical_1gpu" 1 "hierarchical_1gpu_status"
run_unit_test "test_runtime_simulated" 1 "runtime_simulated_status"
phase1_status="PASS"

echo "=== [Pre-Cluster Validation] Phase 2: OpenCL Halo Integration ==="
run_halo_check 1 "halo_np1_status"
run_halo_check 2 "halo_np2_status"
phase2_status="PASS"

echo "=== [Pre-Cluster Validation] Probe Integration (topo_probe + test_probe_runtime_integration) ==="
run_probe_integration 1 "topo_probe_np1_status" "probe_integ_np1_status"
run_probe_integration 2 "topo_probe_np2_status" "probe_integ_np2_status"
probe_integration_status="PASS"

echo "=== [Pre-Cluster Validation] Phase 3: Fast Benchmarks (erad & hwtopolb) ==="
start_telemetry_sampler
run_benchmark_case "kneighbor" "erad" "kneighbor_erad_status"
run_benchmark_case "kneighbor" "hwtopolb" "kneighbor_hwtopolb_status"
run_benchmark_case "leanmd" "erad" "leanmd_erad_status"
run_benchmark_case "leanmd" "hwtopolb" "leanmd_hwtopolb_status"
stop_telemetry_sampler 1
inspect_telemetry_throttling
phase3_status="PASS"

write_status_json "PASS"

echo ""
echo "========================================================================"
echo "=== [Pre-Cluster Validation Summary] Status: PASS ==="
echo "========================================================================"
echo "Phase 1: Unit Tests:               ${phase1_status}"
echo "  - test_topo_metrics:             ${topo_status}"
echo "  - test_algorithms:               ${algo_status}"
echo "  - test_numa_cost:                ${numa_status}"
echo "  - test_contention_power:         ${contention_status}"
echo "  - test_hierarchical:             ${hierarchical_status}"
echo "  - test_0_elements:               ${zero_elements_status}"
echo "  - test_benchmarks:               ${benchmarks_status}"
echo "  - test_hierarchical_1gpu:        ${hierarchical_1gpu_status}"
echo "  - test_runtime_simulated:        ${runtime_simulated_status}"
echo "Phase 2: Halo Integration:         ${phase2_status}"
echo "  - test_async_halo_opencl (np1):  ${halo_np1_status}"
echo "  - test_async_halo_opencl (np2):  ${halo_np2_status}"
echo "Probe Integration:                 ${probe_integration_status}"
echo "  - topo_probe --synthetic (np1):  ${topo_probe_np1_status}"
echo "  - test_probe_runtime_integration (np1): ${probe_integ_np1_status}"
echo "  - topo_probe --synthetic (np2):  ${topo_probe_np2_status}"
echo "  - test_probe_runtime_integration (np2): ${probe_integ_np2_status}"
echo "Phase 3: Fast Benchmarks:          ${phase3_status}"
echo "  - kneighbor (erad):              ${kneighbor_erad_status}"
echo "  - kneighbor (hwtopolb):          ${kneighbor_hwtopolb_status}"
echo "  - leanmd (erad):                 ${leanmd_erad_status}"
echo "  - leanmd (hwtopolb):             ${leanmd_hwtopolb_status}"
echo "Phase 3 GPU Telemetry:             ${TELEMETRY_SAMPLE_COUNT} sample(s) -> ${TELEMETRY_LOG_FILE}"
if [[ "${TELEMETRY_THROTTLING_DETECTED}" == "true" ]]; then
    echo "GPU Clock Throttling:              WARNING (${TELEMETRY_THROTTLE_REASONS_JSON})"
    echo "${TELEMETRY_WARNING}" >&2
else
    echo "GPU Clock Throttling:              NONE"
fi
echo "========================================================================"
echo "Artifacts and logs saved in: ${RUNS_DIR}"
echo "Status file emitted at:     ${RUNS_DIR}/colab_status.json"
exit 0
