#!/usr/bin/env bash
# ==============================================================================
# HARMONY Pre-Cluster Validation: Functional Tests, Profiling, and Fast Benchmarks
# Validation runner for single-node Google Colab GPU environments covering
# Phase 1 (unit tests), Phase 2 (async halo integration), Probe Integration,
# Hardware Profiling, Phase 3 (fast benchmarks with telemetry), and optional
# Phase 4 (scientific examples and VTK snapshots).
# ==============================================================================
set -Eeuo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "${script_dir}/.." && pwd)"

BIN_DIR="${BIN_DIR:-${COLAB_BIN_DIR:-${root_dir}/bin}}"
TEST_BIN_DIR="${TEST_BIN_DIR:-}"
EXAMPLES_DIR="${EXAMPLES_DIR:-${root_dir}/examples}"
RUNS_DIR="${RUNS_DIR:-${root_dir}/runs/colab_$(date +%Y%m%d_%H%M%S)}"
MPI_LAUNCHER="${MPI_LAUNCHER:-mpirun}"
BENCH_STEPS="${BENCH_STEPS:-20}"
BENCH_INTERVAL="${BENCH_INTERVAL:-5}"
BENCH_N="${BENCH_N:-50000}"
BENCH_DEVICE="${BENCH_DEVICE:-}"
TELEMETRY_PROBE_SCRIPT="${TELEMETRY_PROBE_SCRIPT:-${root_dir}/benchmarks/telemetry_probe.sh}"
TELEMETRY_INTERVAL_S="${TELEMETRY_INTERVAL_S:-1}"
EXAMPLES_RANKS="${EXAMPLES_RANKS:-2}"

require_arg() {
    local opt="$1"
    local argc="$2"
    if [[ "${argc}" -lt 2 ]]; then
        echo "ERROR: Option ${opt} requires an argument." >&2
        exit 1
    fi
}

dry_run=0
run_examples=0
examples_only=0
enable_telemetry=1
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
        --examples)
            run_examples=1
            shift
            ;;
        --examples-only)
            run_examples=1
            examples_only=1
            shift
            ;;
        --examples-dir)
            require_arg "$1" "$#"
            EXAMPLES_DIR="$2"
            shift 2
            ;;
        --examples-ranks)
            require_arg "$1" "$#"
            EXAMPLES_RANKS="$2"
            shift 2
            ;;
        --bin-dir)
            require_arg "$1" "$#"
            BIN_DIR="$2"
            shift 2
            ;;
        --test-bin-dir)
            require_arg "$1" "$#"
            TEST_BIN_DIR="$2"
            shift 2
            ;;
        --runs-dir)
            require_arg "$1" "$#"
            RUNS_DIR="$2"
            shift 2
            ;;
        --steps|--iterations)
            require_arg "$1" "$#"
            BENCH_STEPS="$2"
            shift 2
            ;;
        --interval|--balance-interval)
            require_arg "$1" "$#"
            BENCH_INTERVAL="$2"
            shift 2
            ;;
        --n)
            require_arg "$1" "$#"
            BENCH_N="$2"
            shift 2
            ;;
        --device)
            require_arg "$1" "$#"
            BENCH_DEVICE="$2"
            shift 2
            ;;
        --launcher)
            require_arg "$1" "$#"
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
  --examples            Also execute the scientific examples check suite (Phase 4)
  --examples-only       Execute only the scientific examples check suite (Phase 4)
  --examples-dir <DIR>  Directory containing compiled examples (default: examples/)
  --examples-ranks <N>  MPI rank count for scientific examples (default: 2)
  --telemetry           Enable background Phase 3 GPU telemetry (default)
  --no-telemetry        Disable background Phase 3 GPU telemetry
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
if [[ "${COLAB_RUN_EXAMPLES:-0}" == "1" ]]; then
    run_examples=1
fi
if [[ "${COLAB_EXAMPLES_ONLY:-0}" == "1" ]]; then
    run_examples=1
    examples_only=1
fi
if [[ "${COLAB_ENABLE_TELEMETRY:-}" == "0" ]]; then
    enable_telemetry=0
elif [[ "${COLAB_ENABLE_TELEMETRY:-}" == "1" ]]; then
    enable_telemetry=1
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
    mpi_prefix="${MPI_LAUNCHER} --allow-run-as-root --oversubscribe"
    device_flag=""
    if [[ -n "${BENCH_DEVICE}" ]]; then
        device_flag=" --device ${BENCH_DEVICE}"
    fi
    echo "=== [DRY-RUN] HARMONY Pre-Cluster Validation Plan ==="
    echo "Binary Directory:      ${BIN_DIR}"
    echo "Test Binary Directory: ${TEST_BIN_DIR:-${root_dir}/tests/bin}"
    echo "Run Directory:         ${RUNS_DIR}"
    echo "Launcher:              ${mpi_prefix}"
    echo "Benchmark Specs:       N=${BENCH_N}, iterations=${BENCH_STEPS}, balance-interval=${BENCH_INTERVAL}"
    if [[ "${examples_only}" -eq 0 ]]; then
        echo ""
        echo "[DRY-RUN] Phase 1: Unit Tests"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_topo_metrics)"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_algorithms)"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_numa_cost)"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_contention_power)"
        echo "  - ${mpi_prefix} -np 2 $(resolve_test_bin test_hierarchical)"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_0_elements)"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_benchmarks)"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_hierarchical_1gpu)"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_runtime_simulated)"
        echo ""
        echo "[DRY-RUN] Phase 2: OpenCL Halo Integration"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_async_halo_opencl) --require-gpu"
        echo "  - ${mpi_prefix} -np 2 $(resolve_test_bin test_async_halo_opencl) --require-gpu"
        echo ""
        echo "[DRY-RUN] Probe Integration"
        echo "  - ${mpi_prefix} -np 1 ${BIN_DIR}/topo_probe --synthetic --output-json ${RUNS_DIR}/topo_probe_synthetic_np1.json"
        echo "  - ${mpi_prefix} -np 1 $(resolve_test_bin test_probe_runtime_integration) ${RUNS_DIR}/topo_probe_synthetic_np1.json"
        echo "  - ${mpi_prefix} -np 2 ${BIN_DIR}/topo_probe --synthetic --output-json ${RUNS_DIR}/topo_probe_synthetic_np2.json"
        echo "  - ${mpi_prefix} -np 2 $(resolve_test_bin test_probe_runtime_integration) ${RUNS_DIR}/topo_probe_synthetic_np2.json"
        echo ""
        echo "[DRY-RUN] Hardware Profiling"
        echo "  - ${mpi_prefix} -np 2 ${BIN_DIR}/topo_probe --output-json ${RUNS_DIR}/topo_probe_measured.json"
        echo "  - ${mpi_prefix} -np 2 ${BIN_DIR}/migration_profiler ${RUNS_DIR}/migration_profile.txt"
        echo ""
        echo "[DRY-RUN] Phase 3: Fast Benchmarks"
        if [[ "${enable_telemetry}" -eq 1 ]]; then
            echo "  - Background telemetry: ${TELEMETRY_PROBE_SCRIPT} -> ${RUNS_DIR}/hardware_telemetry.log (interval=${TELEMETRY_INTERVAL_S}s)"
        else
            echo "  - Background telemetry: DISABLED (--no-telemetry)"
        fi
        for dry_bench in kneighbor leanmd; do
            for dry_algo in erad hwtopolb; do
                echo "  - ${mpi_prefix} -np 2 ${BIN_DIR}/${dry_bench} --n ${BENCH_N} --iterations ${BENCH_STEPS} --balance-interval ${BENCH_INTERVAL} --balance-algo ${dry_algo} --output-csv ${RUNS_DIR}/${dry_bench}_${dry_algo}.csv --report-csv ${RUNS_DIR}/${dry_bench}_${dry_algo}_report.csv${device_flag}"
            done
        done
    fi
    if [[ "${run_examples}" -eq 1 ]]; then
        echo ""
        echo "Examples Directory:    ${EXAMPLES_DIR}"
        echo "Examples MPI Ranks:    ${EXAMPLES_RANKS}"
        echo "VTK Snapshots Dir:     ${RUNS_DIR}/vtk_snapshots"
        echo "[DRY-RUN] Phase 4: Scientific Examples"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/quickstart_stencil1d/bin/quickstart_stencil1d --n 20000 --iterations 120 --interval 20"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/multi_kernel/bin/multi_kernel --n 50000 --iterations 60 --interval 15"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/his/bin/his --x 8 --y 8 --z 40 --iterations 101 --rebalance-interval 20"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/stencil2d/bin/stencil2d --impl both --kernel map --n 1000003 --flop-repeat 4 --iters 40 --balance-mode dynamic --balance-strategy threshold --rebalance-threshold 0.0001 --balance-warmup 5 --rebalance-interval 10"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/stencil2d/bin/stencil2d --impl both --kernel lu --nx 509 --ny 331 --flop-repeat 4 --chains 4 --iters 40 --balance-mode dynamic --balance-strategy threshold --rebalance-threshold 0.0001 --balance-warmup 5 --rebalance-interval 10"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/his/bin/his --x 8 --y 8 --z 40 --iterations 41 --rebalance-interval 20 --precision double"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/stencil2d/bin/stencil2d --impl both --kernel lu --nx 128 --ny 128 --iters 50"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/stencil2d/bin/stencil2d --impl both --kernel lu --precision double --chains 4 --flop-repeat 8 --nx 128 --ny 128 --iters 40 --balance-mode static --balance-warmup 10 --rebalance-interval 5"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/cardiac_tissue/bin/cardiac_tissue --nx 3 --ny 3 --nz 24 --time 6 --rebalance-interval 100 --check 1"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/his/bin/his_snapshots --x 8 --y 8 --z 40 --iterations 20 --every 10 --output ${RUNS_DIR}/vtk_snapshots/his"
        echo "  - ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np ${EXAMPLES_RANKS} ${EXAMPLES_DIR}/cardiac_tissue/bin/cardiac_snapshots --nx 3 --ny 3 --nz 24 --time 2 --every 1 --output ${RUNS_DIR}/vtk_snapshots/cardiac"
    fi
    echo "=== [DRY-RUN] Validation plan displayed successfully ==="
    exit 0
fi

# Verify required binaries exist and are executable
if [[ "${examples_only}" -eq 0 ]]; then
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
        "${BIN_DIR}/migration_profiler" \
        "${BIN_DIR}/kneighbor" \
        "${BIN_DIR}/leanmd"; do
        if [[ ! -x "${bin_path}" ]]; then
            echo "ERROR: Missing required binary: ${bin_path}" >&2
            echo "Please compile all targets first using 'bash colab/build.sh'." >&2
            exit 1
        fi
    done
fi

if [[ "${run_examples}" -eq 1 ]]; then
    for ex_bin in \
        "${EXAMPLES_DIR}/quickstart_stencil1d/bin/quickstart_stencil1d" \
        "${EXAMPLES_DIR}/multi_kernel/bin/multi_kernel" \
        "${EXAMPLES_DIR}/his/bin/his" \
        "${EXAMPLES_DIR}/his/bin/his_snapshots" \
        "${EXAMPLES_DIR}/stencil2d/bin/stencil2d" \
        "${EXAMPLES_DIR}/cardiac_tissue/bin/cardiac_tissue" \
        "${EXAMPLES_DIR}/cardiac_tissue/bin/cardiac_snapshots"; do
        if [[ ! -x "${ex_bin}" ]]; then
            echo "ERROR: Missing required example binary: ${ex_bin}" >&2
            echo "Please compile examples first using 'bash colab/build.sh --examples'." >&2
            exit 1
        fi
    done
fi

mkdir -p "${RUNS_DIR}"

init_state="PENDING"
[[ "${examples_only}" -eq 1 ]] && init_state="SKIPPED"

phase1_status="${init_state}"
topo_status="${init_state}"
algo_status="${init_state}"
numa_status="${init_state}"
contention_status="${init_state}"
hierarchical_status="${init_state}"
zero_elements_status="${init_state}"
benchmarks_status="${init_state}"
hierarchical_1gpu_status="${init_state}"
runtime_simulated_status="${init_state}"

phase2_status="${init_state}"
halo_np1_status="${init_state}"
halo_np2_status="${init_state}"

probe_integration_status="${init_state}"
topo_probe_np1_status="${init_state}"
probe_integ_np1_status="${init_state}"
topo_probe_np2_status="${init_state}"
probe_integ_np2_status="${init_state}"

hardware_profiling_status="${init_state}"
topo_probe_measured_status="${init_state}"
migration_profiler_status="${init_state}"

phase3_status="${init_state}"
kneighbor_erad_status="${init_state}"
kneighbor_hwtopolb_status="${init_state}"
leanmd_erad_status="${init_state}"
leanmd_hwtopolb_status="${init_state}"

ex_init_state="SKIPPED"
[[ "${run_examples}" -eq 1 ]] && ex_init_state="PENDING"

phase4_examples_status="${ex_init_state}"
ex_quickstart_stencil1d_status="${ex_init_state}"
ex_multi_kernel_status="${ex_init_state}"
ex_his_status="${ex_init_state}"
ex_his_double_status="${ex_init_state}"
ex_stencil2d_map_status="${ex_init_state}"
ex_stencil2d_lu_status="${ex_init_state}"
ex_stencil2d_lu_default_status="${ex_init_state}"
ex_stencil2d_double_static_status="${ex_init_state}"
ex_cardiac_tissue_status="${ex_init_state}"
ex_his_snapshots_status="${ex_init_state}"
ex_cardiac_snapshots_status="${ex_init_state}"
vtk_snapshots_dir="${RUNS_DIR}/vtk_snapshots"

TELEMETRY_PID=""
TELEMETRY_LOG_FILE=""
TELEMETRY_SAMPLE_COUNT=0
TELEMETRY_THROTTLING_DETECTED="false"
TELEMETRY_THROTTLE_REASONS_JSON="[]"
TELEMETRY_WARNING=""

write_status_json() {
    local current_status="$1"
    local status_file="${RUNS_DIR}/colab_status.json"
    local timestamp
    timestamp="$(date -Iseconds 2>/dev/null || date)"
    COLAB_OVERALL_STATUS="${current_status}" \
    COLAB_STATUS_FILE="${status_file}" \
    COLAB_RUN_DIR="${RUNS_DIR}" \
    COLAB_TIMESTAMP="${timestamp}" \
    COLAB_PHASE1_STATUS="${phase1_status}" \
    COLAB_TOPO_METRICS_STATUS="${topo_status}" \
    COLAB_ALGORITHMS_STATUS="${algo_status}" \
    COLAB_NUMA_COST_STATUS="${numa_status}" \
    COLAB_CONTENTION_POWER_STATUS="${contention_status}" \
    COLAB_HIERARCHICAL_STATUS="${hierarchical_status}" \
    COLAB_PHASE2_STATUS="${phase2_status}" \
    COLAB_HALO_NP1_STATUS="${halo_np1_status}" \
    COLAB_HALO_NP2_STATUS="${halo_np2_status}" \
    COLAB_PHASE3_STATUS="${phase3_status}" \
    COLAB_KNEIGHBOR_ERAD_STATUS="${kneighbor_erad_status}" \
    COLAB_KNEIGHBOR_HWTOPOLB_STATUS="${kneighbor_hwtopolb_status}" \
    COLAB_LEANMD_ERAD_STATUS="${leanmd_erad_status}" \
    COLAB_LEANMD_HWTOPOLB_STATUS="${leanmd_hwtopolb_status}" \
    TELEMETRY_ENABLED="${enable_telemetry}" \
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
    COLAB_HARDWARE_PROFILING_STATUS="$hardware_profiling_status" \
    COLAB_TOPO_PROBE_MEASURED_STATUS="$topo_probe_measured_status" \
    COLAB_MIGRATION_PROFILER_STATUS="$migration_profiler_status" \
    COLAB_EXAMPLES_ONLY="$examples_only" \
    COLAB_PHASE4_EXAMPLES_STATUS="$phase4_examples_status" \
    COLAB_EX_QUICKSTART_STATUS="$ex_quickstart_stencil1d_status" \
    COLAB_EX_MULTI_KERNEL_STATUS="$ex_multi_kernel_status" \
    COLAB_EX_HIS_STATUS="$ex_his_status" \
    COLAB_EX_HIS_DOUBLE_STATUS="$ex_his_double_status" \
    COLAB_EX_STENCIL2D_MAP_STATUS="$ex_stencil2d_map_status" \
    COLAB_EX_STENCIL2D_LU_STATUS="$ex_stencil2d_lu_status" \
    COLAB_EX_STENCIL2D_LU_DEFAULT_STATUS="$ex_stencil2d_lu_default_status" \
    COLAB_EX_STENCIL2D_DOUBLE_STATIC_STATUS="$ex_stencil2d_double_static_status" \
    COLAB_EX_CARDIAC_TISSUE_STATUS="$ex_cardiac_tissue_status" \
    COLAB_EX_HIS_SNAPSHOTS_STATUS="$ex_his_snapshots_status" \
    COLAB_EX_CARDIAC_SNAPSHOTS_STATUS="$ex_cardiac_snapshots_status" \
    COLAB_VTK_SNAPSHOTS_DIR="$vtk_snapshots_dir" \
    python3 - <<'PY'
import glob
import json
import os

env = os.environ
throttle_reasons = json.loads(env.get("TELEMETRY_THROTTLE_REASONS_JSON", "[]") or "[]")
warning_raw = env.get("TELEMETRY_WARNING", "")
telemetry_data = {
    "enabled": env.get("TELEMETRY_ENABLED", "1") == "1",
    "log_file": env.get("TELEMETRY_LOG_FILE", "") or None,
    "sample_count": int(env.get("TELEMETRY_SAMPLE_COUNT", "0") or "0"),
    "throttling_detected": env.get("TELEMETRY_THROTTLING_DETECTED", "false").lower() == "true",
    "throttle_reasons": throttle_reasons,
    "warning": warning_raw if warning_raw else None,
}

def _count_nonempty_vtk(subdir):
    if not os.path.isdir(subdir):
        return 0
    return sum(1 for p in glob.glob(os.path.join(subdir, "*.vtk")) if os.path.getsize(p) > 0)

vtk_dir = env["COLAB_VTK_SNAPSHOTS_DIR"]
phase4_data = {
    "status": env["COLAB_PHASE4_EXAMPLES_STATUS"],
    "vtk_snapshots_dir": vtk_dir,
    "his_vtk_count": _count_nonempty_vtk(os.path.join(vtk_dir, "his")),
    "cardiac_vtk_count": _count_nonempty_vtk(os.path.join(vtk_dir, "cardiac")),
    "quickstart_stencil1d": env["COLAB_EX_QUICKSTART_STATUS"],
    "multi_kernel": env["COLAB_EX_MULTI_KERNEL_STATUS"],
    "his": env["COLAB_EX_HIS_STATUS"],
    "his_double": env["COLAB_EX_HIS_DOUBLE_STATUS"],
    "stencil2d_map": env["COLAB_EX_STENCIL2D_MAP_STATUS"],
    "stencil2d_lu": env["COLAB_EX_STENCIL2D_LU_STATUS"],
    "stencil2d_lu_default": env["COLAB_EX_STENCIL2D_LU_DEFAULT_STATUS"],
    "stencil2d_double_static": env["COLAB_EX_STENCIL2D_DOUBLE_STATIC_STATUS"],
    "cardiac_tissue": env["COLAB_EX_CARDIAC_TISSUE_STATUS"],
    "his_snapshots": env["COLAB_EX_HIS_SNAPSHOTS_STATUS"],
    "cardiac_snapshots": env["COLAB_EX_CARDIAC_SNAPSHOTS_STATUS"],
}

overall_status = env["COLAB_OVERALL_STATUS"]
run_dir = env["COLAB_RUN_DIR"]
timestamp = env["COLAB_TIMESTAMP"]
status_file = env["COLAB_STATUS_FILE"]
if env.get("COLAB_EXAMPLES_ONLY") == "1" and os.path.isfile(status_file):
    with open(status_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    phases = data.setdefault("phases", {})
    phases["phase4_examples"] = phase4_data
    any_fail = overall_status == "FAIL" or any(
        isinstance(p, dict) and p.get("status") == "FAIL"
        for p in phases.values()
    )
    data["status"] = "FAIL" if any_fail else "PASS"
    data["run_dir"] = run_dir
    data["timestamp"] = timestamp
else:
    data = {
        "status": overall_status,
        "phases": {
            "phase1_unit_tests": {
                "status": env["COLAB_PHASE1_STATUS"],
                "test_topo_metrics": env["COLAB_TOPO_METRICS_STATUS"],
                "test_algorithms": env["COLAB_ALGORITHMS_STATUS"],
                "test_numa_cost": env["COLAB_NUMA_COST_STATUS"],
                "test_contention_power": env["COLAB_CONTENTION_POWER_STATUS"],
                "test_hierarchical": env["COLAB_HIERARCHICAL_STATUS"],
                "test_0_elements": env["COLAB_TEST_0_ELEMENTS_STATUS"],
                "test_benchmarks": env["COLAB_TEST_BENCHMARKS_STATUS"],
                "test_hierarchical_1gpu": env["COLAB_TEST_HIERARCHICAL_1GPU_STATUS"],
                "test_runtime_simulated": env["COLAB_TEST_RUNTIME_SIMULATED_STATUS"],
            },
            "phase2_halo_integration": {
                "status": env["COLAB_PHASE2_STATUS"],
                "test_async_halo_opencl_np1": env["COLAB_HALO_NP1_STATUS"],
                "test_async_halo_opencl_np2": env["COLAB_HALO_NP2_STATUS"],
            },
            "probe_integration": {
                "status": env["COLAB_PROBE_INTEGRATION_STATUS"],
                "topo_probe_synthetic_np1": env["COLAB_TOPO_PROBE_NP1_STATUS"],
                "test_probe_runtime_integration_np1": env["COLAB_PROBE_INTEG_NP1_STATUS"],
                "topo_probe_synthetic_np2": env["COLAB_TOPO_PROBE_NP2_STATUS"],
                "test_probe_runtime_integration_np2": env["COLAB_PROBE_INTEG_NP2_STATUS"],
            },
            "hardware_profiling": {
                "status": env["COLAB_HARDWARE_PROFILING_STATUS"],
                "topo_probe_measured": env["COLAB_TOPO_PROBE_MEASURED_STATUS"],
                "migration_profiler": env["COLAB_MIGRATION_PROFILER_STATUS"],
                "topo_probe_json": os.path.join(run_dir, "topo_probe_measured.json"),
                "migration_profile": os.path.join(run_dir, "migration_profile.txt"),
            },
            "phase3_fast_benchmarks": {
                "status": env["COLAB_PHASE3_STATUS"],
                "kneighbor_erad": env["COLAB_KNEIGHBOR_ERAD_STATUS"],
                "kneighbor_hwtopolb": env["COLAB_KNEIGHBOR_HWTOPOLB_STATUS"],
                "leanmd_erad": env["COLAB_LEANMD_ERAD_STATUS"],
                "leanmd_hwtopolb": env["COLAB_LEANMD_HWTOPOLB_STATUS"],
            },
            "phase4_examples": phase4_data,
        },
        "telemetry": telemetry_data,
        "run_dir": run_dir,
        "timestamp": timestamp,
    }
with open(status_file, "w", encoding="utf-8") as f:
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
        TELEMETRY_WARNING="WARNING: Telemetry unavailable (probe script missing: ${probe_script})."
        echo "${TELEMETRY_WARNING}" >&2
        return 0
    fi

    python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
        bash -c '
            probe_script="$1"
            telemetry_log="$2"
            interval="$3"
            trap "exit 0" TERM INT HUP
            while true; do
                now="$(date -u +"%Y-%m-%d %H:%M:%S" 2>/dev/null || date +"%Y-%m-%d %H:%M:%S")"
                echo "# [telemetry] phase=phase3 timestamp=${now}" >> "${telemetry_log}"
                bash "${probe_script}" >> "${telemetry_log}" 2>&1 || true
                sleep "${interval}" || break
            done
        ' _ "${probe_script}" "${telemetry_log}" "${interval}" >/dev/null 2>&1 &
    TELEMETRY_PID=$!
}

kill_process_tree() {
    local root_pid="$1"
    [[ -n "${root_pid}" ]] || return 0
    kill -TERM -- -"${root_pid}" 2>/dev/null || true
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
    kill -TERM -- -"${TELEMETRY_PID}" 2>/dev/null || true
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
    parsed="$(python3 "${script_dir}/visualize_validation.py" --inspect-telemetry "${telemetry_log}")"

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

fail_stage() {
    local phase_var="$1"
    local status_var="$2"
    local message="$3"
    local log_file="${4:-}"
    local exit_code="${5:-1}"

    if [[ -n "${status_var}" ]]; then
        printf -v "${status_var}" '%s' "FAIL"
    fi
    if [[ -n "${phase_var}" ]]; then
        printf -v "${phase_var}" '%s' "FAIL"
    fi
    echo "    FAIL: ${message}" >&2
    if [[ -n "${log_file}" && -f "${log_file}" ]]; then
        cat "${log_file}" >&2
    fi
    cleanup_on_error
    exit "${exit_code}"
}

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
        fail_stage "phase1_status" "${status_var}" "${test_name} failed (see ${log_file})" "${log_file}" 1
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
        local msg="test_async_halo_opencl --require-gpu (-np ${ranks}) exited with code ${rc}"
        if [[ $rc -eq 77 ]]; then
            msg="test_async_halo_opencl --require-gpu (-np ${ranks}) exited with code 77 (SKIP rejected in fail-closed GPU mode)"
        fi
        fail_stage "phase2_status" "${status_var}" "${msg}" "${log_file}" "${rc}"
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
        local msg="topo_probe --synthetic (-np ${ranks}) did not emit non-empty JSON: ${probe_json}"
        local exit_rc=1
        if [[ $rc -ne 0 ]]; then
            msg="topo_probe --synthetic (-np ${ranks}) exited with code ${rc}"
            exit_rc="${rc}"
        fi
        fail_stage "probe_integration_status" "${probe_status_var}" "${msg}" "${probe_log}" "${exit_rc}"
    fi
    printf -v "${probe_status_var}" '%s' "PASS"
    echo "    PASS: topo_probe --synthetic (-np ${ranks})"

    rc=0
    echo "--> Executing test_probe_runtime_integration (-np ${ranks})..."
    ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np "${ranks}" "${integ_bin}" "${probe_json}" > "${integ_log}" 2>&1 || rc=$?
    if [[ $rc -ne 0 ]]; then
        fail_stage "probe_integration_status" "${integ_status_var}" "test_probe_runtime_integration (-np ${ranks}) exited with code ${rc}" "${integ_log}" "${rc}"
    fi
    printf -v "${integ_status_var}" '%s' "PASS"
    echo "    PASS: test_probe_runtime_integration (-np ${ranks})"
}

run_hardware_profiling() {
    local probe_bin="${BIN_DIR}/topo_probe"
    local probe_json="${RUNS_DIR}/topo_probe_measured.json"
    local probe_log="${RUNS_DIR}/topo_probe_measured.log"
    local profiler_bin="${BIN_DIR}/migration_profiler"
    local profile_out="${RUNS_DIR}/migration_profile.txt"
    local profiler_log="${RUNS_DIR}/migration_profiler.log"
    local rc=0

    rm -f "${probe_json}"
    echo "--> Executing topo_probe in measured mode (-np 2)..."
    ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np 2 "${probe_bin}" --output-json "${probe_json}" > "${probe_log}" 2>&1 || rc=$?
    if [[ $rc -ne 0 ]] || [[ ! -s "${probe_json}" ]]; then
        local msg="topo_probe (measured) did not emit non-empty JSON: ${probe_json}"
        local exit_rc=1
        if [[ $rc -ne 0 ]]; then
            msg="topo_probe (measured) exited with code ${rc}"
            exit_rc="${rc}"
        fi
        fail_stage "hardware_profiling_status" "topo_probe_measured_status" "${msg}" "${probe_log}" "${exit_rc}"
    fi

    if ! python3 - "${probe_json}" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
if data.get("synthetic") is not False:
    sys.exit(1)
PY
    then
        fail_stage "hardware_profiling_status" "topo_probe_measured_status" "topo_probe (measured) JSON is invalid or marked synthetic: ${probe_json}" "${probe_log}" 1
    fi
    topo_probe_measured_status="PASS"
    echo "    PASS: topo_probe (measured) -> ${probe_json}"

    rc=0
    rm -f "${profile_out}"
    echo "--> Executing migration_profiler (-np 2)..."
    ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np 2 "${profiler_bin}" "${profile_out}" > "${profiler_log}" 2>&1 || rc=$?
    if [[ $rc -ne 0 ]] || [[ ! -s "${profile_out}" ]]; then
        local msg="migration_profiler did not emit non-empty profile: ${profile_out}"
        local exit_rc=1
        if [[ $rc -ne 0 ]]; then
            msg="migration_profiler exited with code ${rc}"
            exit_rc="${rc}"
        fi
        fail_stage "hardware_profiling_status" "migration_profiler_status" "${msg}" "${profiler_log}" "${exit_rc}"
    fi
    migration_profiler_status="PASS"
    hardware_profiling_status="PASS"
    echo "    PASS: migration_profiler -> ${profile_out}"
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
        local msg="${bench} (${algo_lower}) verification failed or non-finite output detected!"
        if [[ $bench_rc -ne 0 ]]; then
            msg="${bench} (${algo_lower}) exited with non-zero code ${bench_rc}"
        fi
        fail_stage "phase3_status" "${status_var}" "${msg}" "${bench_log}" 1
    fi

    local csv_spec csv_flag csv_path
    for csv_spec in "--output-csv:${bench_csv}" "--report-csv:${bench_report_csv}"; do
        csv_flag="${csv_spec%%:*}"
        csv_path="${csv_spec#*:}"
        if [[ ! -s "${csv_path}" ]]; then
            fail_stage "phase3_status" "${status_var}" "${bench} (${algo_lower}) missing or empty ${csv_flag} artifact: ${csv_path}" "${bench_log}" 1
        fi
    done

    printf -v "${status_var}" '%s' "PASS"
    echo "    PASS: ${bench} (${algo_lower}) completed and verified finite"
}

run_example_check() {
    local check_name="$1"
    local bin_rel="$2"
    local status_var="$3"
    local supports_device="$4"
    shift 4
    local ex_bin="${EXAMPLES_DIR}/${bin_rel}"
    local log_file="${RUNS_DIR}/example_${check_name}.log"
    local rc=0

    local cmd=(
        ${MPI_LAUNCHER} --allow-run-as-root --oversubscribe -np "${EXAMPLES_RANKS}"
        "${ex_bin}"
        "$@"
    )
    if [[ "${supports_device}" == "1" ]] && [[ "${BENCH_DEVICE}" == "all" || "${BENCH_DEVICE}" == "gpu" || "${BENCH_DEVICE}" == "cpu" ]]; then
        cmd+=(--device "${BENCH_DEVICE}")
    fi

    echo "--> Executing example ${check_name} (-np ${EXAMPLES_RANKS})..."
    "${cmd[@]}" > "${log_file}" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then
        printf -v "${status_var}" '%s' "PASS"
        echo "    PASS: ${check_name}"
    else
        fail_stage "phase4_examples_status" "${status_var}" "example ${check_name} failed with code ${rc} (see ${log_file})" "${log_file}" 1
    fi
}

run_example_snapshot_check() {
    local check_name="$1"
    local bin_rel="$2"
    local status_var="$3"
    local vtk_out_dir="$4"
    shift 4

    mkdir -p "${vtk_out_dir}"
    rm -f "${vtk_out_dir}"/*.vtk

    run_example_check "${check_name}" "${bin_rel}" "${status_var}" "1" "$@" --output "${vtk_out_dir}"

    local vtk_count=0
    local empty_count=0
    local f
    shopt -s nullglob
    for f in "${vtk_out_dir}"/*.vtk; do
        if [[ -s "${f}" ]]; then
            vtk_count=$((vtk_count + 1))
        else
            empty_count=$((empty_count + 1))
        fi
    done
    shopt -u nullglob

    if [[ "${vtk_count}" -lt 1 || "${empty_count}" -gt 0 ]]; then
        fail_stage "phase4_examples_status" "${status_var}" "${check_name} did not produce valid non-empty .vtk snapshots in ${vtk_out_dir} (valid=${vtk_count}, empty=${empty_count})" "" 1
    fi
    echo "    Preserved ${vtk_count} .vtk snapshot(s) in ${vtk_out_dir}"
}

if [[ "${examples_only}" -eq 0 ]]; then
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

    echo "=== [Pre-Cluster Validation] Hardware Profiling (topo_probe measured + migration_profiler) ==="
    run_hardware_profiling

    echo "=== [Pre-Cluster Validation] Phase 3: Fast Benchmarks (erad & hwtopolb) ==="
    if [[ "${enable_telemetry}" -eq 1 ]]; then
        start_telemetry_sampler
    fi
    run_benchmark_case "kneighbor" "erad" "kneighbor_erad_status"
    run_benchmark_case "kneighbor" "hwtopolb" "kneighbor_hwtopolb_status"
    run_benchmark_case "leanmd" "erad" "leanmd_erad_status"
    run_benchmark_case "leanmd" "hwtopolb" "leanmd_hwtopolb_status"
    if [[ "${enable_telemetry}" -eq 1 ]]; then
        stop_telemetry_sampler 1
        inspect_telemetry_throttling
    fi
    phase3_status="PASS"
fi

if [[ "${run_examples}" -eq 1 ]]; then
    echo "=== [Pre-Cluster Validation] Phase 4: Scientific Examples ==="
    # Invokes prebuilt example binaries directly rather than examples/run_checks.sh
    # because run_checks.sh rebuilds unconditionally and lacks --device/VTK dir controls.
    run_example_check "quickstart_stencil1d" "quickstart_stencil1d/bin/quickstart_stencil1d" "ex_quickstart_stencil1d_status" "0" \
        --n 20000 --iterations 120 --interval 20
    run_example_check "multi_kernel" "multi_kernel/bin/multi_kernel" "ex_multi_kernel_status" "0" \
        --n 50000 --iterations 60 --interval 15
    run_example_check "his" "his/bin/his" "ex_his_status" "1" \
        --x 8 --y 8 --z 40 --iterations 101 --rebalance-interval 20
    run_example_check "stencil2d_map" "stencil2d/bin/stencil2d" "ex_stencil2d_map_status" "1" \
        --impl both --kernel map --n 1000003 --flop-repeat 4 --iters 40 \
        --balance-mode dynamic --balance-strategy threshold --rebalance-threshold 0.0001 --balance-warmup 5 --rebalance-interval 10
    run_example_check "stencil2d_lu" "stencil2d/bin/stencil2d" "ex_stencil2d_lu_status" "1" \
        --impl both --kernel lu --nx 509 --ny 331 --flop-repeat 4 --chains 4 --iters 40 \
        --balance-mode dynamic --balance-strategy threshold --rebalance-threshold 0.0001 --balance-warmup 5 --rebalance-interval 10
    run_example_check "his_double" "his/bin/his" "ex_his_double_status" "1" \
        --x 8 --y 8 --z 40 --iterations 41 --rebalance-interval 20 --precision double
    run_example_check "stencil2d_lu_default" "stencil2d/bin/stencil2d" "ex_stencil2d_lu_default_status" "1" \
        --impl both --kernel lu --nx 128 --ny 128 --iters 50
    run_example_check "stencil2d_double_static" "stencil2d/bin/stencil2d" "ex_stencil2d_double_static_status" "1" \
        --impl both --kernel lu --precision double --chains 4 --flop-repeat 8 \
        --nx 128 --ny 128 --iters 40 --balance-mode static --balance-warmup 10 --rebalance-interval 5
    run_example_check "cardiac_tissue" "cardiac_tissue/bin/cardiac_tissue" "ex_cardiac_tissue_status" "1" \
        --nx 3 --ny 3 --nz 24 --time 6 --rebalance-interval 100 --check 1
    run_example_snapshot_check "his_snapshots" "his/bin/his_snapshots" "ex_his_snapshots_status" \
        "${vtk_snapshots_dir}/his" --x 8 --y 8 --z 40 --iterations 20 --every 10
    run_example_snapshot_check "cardiac_snapshots" "cardiac_tissue/bin/cardiac_snapshots" "ex_cardiac_snapshots_status" \
        "${vtk_snapshots_dir}/cardiac" --nx 3 --ny 3 --nz 24 --time 2 --every 1
    phase4_examples_status="PASS"
fi

write_status_json "PASS"

echo ""
echo "========================================================================"
echo "=== [Pre-Cluster Validation Summary] Status: PASS ==="
echo "========================================================================"
if [[ "${examples_only}" -eq 0 ]]; then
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
    echo "Hardware Profiling:                ${hardware_profiling_status}"
    echo "  - topo_probe (measured):         ${topo_probe_measured_status}"
    echo "  - migration_profiler:            ${migration_profiler_status}"
    echo "Phase 3: Fast Benchmarks:          ${phase3_status}"
    echo "  - kneighbor (erad):              ${kneighbor_erad_status}"
    echo "  - kneighbor (hwtopolb):          ${kneighbor_hwtopolb_status}"
    echo "  - leanmd (erad):                 ${leanmd_erad_status}"
    echo "  - leanmd (hwtopolb):             ${leanmd_hwtopolb_status}"
    if [[ "${enable_telemetry}" -eq 1 ]]; then
        echo "Phase 3 GPU Telemetry:             ${TELEMETRY_SAMPLE_COUNT} sample(s) -> ${TELEMETRY_LOG_FILE}"
        if [[ "${TELEMETRY_THROTTLING_DETECTED}" == "true" ]]; then
            echo "GPU Clock Throttling:              WARNING (${TELEMETRY_THROTTLE_REASONS_JSON})"
            echo "${TELEMETRY_WARNING}" >&2
        else
            echo "GPU Clock Throttling:              NONE"
        fi
    else
        echo "Phase 3 GPU Telemetry:             DISABLED (--no-telemetry)"
    fi
fi
if [[ "${run_examples}" -eq 1 ]]; then
    echo "Phase 4: Scientific Examples:      ${phase4_examples_status}"
    echo "  - quickstart_stencil1d:          ${ex_quickstart_stencil1d_status}"
    echo "  - multi_kernel:                  ${ex_multi_kernel_status}"
    echo "  - his:                           ${ex_his_status}"
    echo "  - stencil2d_map:                 ${ex_stencil2d_map_status}"
    echo "  - stencil2d_lu:                  ${ex_stencil2d_lu_status}"
    echo "  - his_double:                    ${ex_his_double_status}"
    echo "  - stencil2d_lu_default:          ${ex_stencil2d_lu_default_status}"
    echo "  - stencil2d_double_static:       ${ex_stencil2d_double_static_status}"
    echo "  - cardiac_tissue:                ${ex_cardiac_tissue_status}"
    echo "  - his_snapshots:                 ${ex_his_snapshots_status}"
    echo "  - cardiac_snapshots:             ${ex_cardiac_snapshots_status}"
    echo "  - VTK snapshots preserved in:    ${vtk_snapshots_dir}"
fi
echo "========================================================================"
echo "Artifacts and logs saved in: ${RUNS_DIR}"
echo "Status file emitted at:     ${RUNS_DIR}/colab_status.json"
exit 0
