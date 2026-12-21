#!/usr/bin/env bash
# ==============================================================================
# HARMONY Pre-Cluster Validation: Refactored C++17 Build Automation
# Builds lib, tools, benchmarks, and tests via the unified ./build.sh system.
# ==============================================================================
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd "${script_dir}/.." && pwd)"

BUILD_SCRIPT="${BUILD_SCRIPT:-${root_dir}/build.sh}"
LIB_DIR="${LIB_DIR:-${root_dir}/lib}"
BIN_DIR="${BIN_DIR:-${root_dir}/bin}"
TEST_BIN_DIR="${TEST_BIN_DIR:-${root_dir}/tests/bin}"
EXAMPLES_DIR="${EXAMPLES_DIR:-${root_dir}/examples}"

dry_run=0
build_examples=0
build_all=0
build_opts=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            dry_run=1
            shift
            ;;
        --examples)
            build_examples=1
            shift
            ;;
        --all)
            build_all=1
            build_examples=1
            shift
            ;;
        -d|--debug)
            build_opts+=("-d")
            shift
            ;;
        -r|--release)
            build_opts+=("-r")
            shift
            ;;
        -j)
            if [[ $# -lt 2 ]]; then
                echo "Error: -j requires a job count argument" >&2
                exit 1
            fi
            build_opts+=("-j" "$2")
            shift 2
            ;;
        -q|-v)
            build_opts+=("$1")
            shift
            ;;
        -h|--help)
            cat << 'EOF'
Usage: colab/build.sh [OPTIONS]

Builds HARMONY library, tools, benchmarks, and tests for Pre-Cluster Validation
using the repository's ./build.sh script (default targets: lib tools benchmarks tests).

Options:
  --dry-run       Display build command and target binaries without compiling
  --examples      Also build and verify scientific examples target (examples)
  --all           Build unified ./build.sh all target (lib, tools, benchmarks,
                  examples, tests) and verify libharmony.a plus all binaries
                  (scientific workloads: his, ocean, lu, map, cardiac_tissue)
  -d, --debug     Pass -d (debug build) to ./build.sh
  -r, --release   Pass -r (release build, default) to ./build.sh
  -j N            Pass -j N parallel jobs to ./build.sh
  -q              Quiet output
  -v              Verbose compiler output
  -h, --help      Show this help message and exit

Environment:
  COLAB_BUILD_DRY_RUN=1   Same as --dry-run
  COLAB_BUILD_EXAMPLES=1  Same as --examples
  COLAB_BUILD_ALL=1       Same as --all
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "${COLAB_BUILD_DRY_RUN:-0}" == "1" || "${DRY_RUN:-0}" == "1" ]]; then
    dry_run=1
fi
if [[ "${COLAB_BUILD_EXAMPLES:-0}" == "1" ]]; then
    build_examples=1
fi
if [[ "${COLAB_BUILD_ALL:-0}" == "1" ]]; then
    build_all=1
    build_examples=1
fi

if [[ -z "${MPICXX:-}" && -n "${CXX:-}" ]]; then
    export MPICXX="${CXX}"
fi
if [[ -z "${EXTRA_CXXFLAGS:-}" && -n "${CXXFLAGS:-}" ]]; then
    export EXTRA_CXXFLAGS="${CXXFLAGS}"
fi
export OPENCL_INCLUDE_DIR="${OPENCL_INCLUDE_DIR:-}"
export OPENCL_LIBRARY_DIR="${OPENCL_LIBRARY_DIR:-}"
export CL_TARGET_OPENCL_VERSION="${CL_TARGET_OPENCL_VERSION:-300}"

if [[ "${build_all}" -eq 1 ]]; then
    targets=(all)
else
    targets=(lib tools benchmarks tests)
    if [[ "${build_examples}" -eq 1 ]]; then
        targets+=(examples)
    fi
fi
example_bins=(
    "${EXAMPLES_DIR}/quickstart_stencil1d/bin/quickstart_stencil1d"
    "${EXAMPLES_DIR}/multi_kernel/bin/multi_kernel"
    "${EXAMPLES_DIR}/his/bin/his"
    "${EXAMPLES_DIR}/his/bin/his_snapshots"
    "${EXAMPLES_DIR}/stencil2d/bin/stencil2d"
    "${EXAMPLES_DIR}/cardiac_tissue/bin/cardiac_tissue"
    "${EXAMPLES_DIR}/cardiac_tissue/bin/cardiac_snapshots"
)

echo "=== [Colab Build] Root Build Script: ${BUILD_SCRIPT} ==="
echo "=== [Colab Build] Targets: ${targets[*]} ==="
echo "=== [Colab Build] Binary Dir: ${BIN_DIR} | Test Binary Dir: ${TEST_BIN_DIR} ==="
if [[ "${build_examples}" -eq 1 ]]; then
    echo "=== [Colab Build] Examples Dir: ${EXAMPLES_DIR} ==="
fi

if [[ "${dry_run}" -eq 1 ]]; then
    if [[ ${#build_opts[@]} -gt 0 ]]; then
        echo "[DRY-RUN] Command: ${BUILD_SCRIPT} ${build_opts[*]} ${targets[*]}"
    else
        echo "[DRY-RUN] Command: ${BUILD_SCRIPT} ${targets[*]}"
    fi
    echo "[DRY-RUN] Expected library: ${LIB_DIR}/libharmony.a"
    echo "[DRY-RUN] Expected binaries: ${BIN_DIR}/topo_probe ${BIN_DIR}/migration_profiler ${BIN_DIR}/kneighbor ${BIN_DIR}/leanmd"
    echo "[DRY-RUN] Expected tests: ${TEST_BIN_DIR}/test_topo_metrics ${TEST_BIN_DIR}/test_algorithms ${TEST_BIN_DIR}/test_numa_cost ${TEST_BIN_DIR}/test_contention_power ${TEST_BIN_DIR}/test_hierarchical ${TEST_BIN_DIR}/test_0_elements ${TEST_BIN_DIR}/test_benchmarks ${TEST_BIN_DIR}/test_hierarchical_1gpu ${TEST_BIN_DIR}/test_runtime_simulated ${TEST_BIN_DIR}/test_probe_runtime_integration ${TEST_BIN_DIR}/test_async_halo_opencl"
    if [[ "${build_examples}" -eq 1 ]]; then
        echo "[DRY-RUN] Expected examples: ${example_bins[*]}"
        echo "[DRY-RUN] Scientific workloads: his=${EXAMPLES_DIR}/his/bin/his ocean=${EXAMPLES_DIR}/stencil2d/bin/stencil2d(--kernel ocean) lu=${EXAMPLES_DIR}/stencil2d/bin/stencil2d(--kernel lu) map=${EXAMPLES_DIR}/stencil2d/bin/stencil2d(--kernel map) cardiac_tissue=${EXAMPLES_DIR}/cardiac_tissue/bin/cardiac_tissue"
    fi
    echo "=== [Colab Build] Dry-run completed successfully ==="
    exit 0
fi

if [[ ! -f "${BUILD_SCRIPT}" ]]; then
    echo "ERROR: Build script not found: ${BUILD_SCRIPT}" >&2
    exit 1
fi

(cd "${root_dir}" && bash "${BUILD_SCRIPT}" "${build_opts[@]}" "${targets[@]}")

if [[ "${build_all}" -eq 1 && ! -f "${LIB_DIR}/libharmony.a" ]]; then
    echo "ERROR: Missing expected library after build: ${LIB_DIR}/libharmony.a" >&2
    exit 1
fi

required_bins=(
    "${BIN_DIR}/topo_probe"
    "${BIN_DIR}/migration_profiler"
    "${BIN_DIR}/kneighbor"
    "${BIN_DIR}/leanmd"
    "${TEST_BIN_DIR}/test_topo_metrics"
    "${TEST_BIN_DIR}/test_algorithms"
    "${TEST_BIN_DIR}/test_numa_cost"
    "${TEST_BIN_DIR}/test_contention_power"
    "${TEST_BIN_DIR}/test_hierarchical"
    "${TEST_BIN_DIR}/test_0_elements"
    "${TEST_BIN_DIR}/test_benchmarks"
    "${TEST_BIN_DIR}/test_hierarchical_1gpu"
    "${TEST_BIN_DIR}/test_runtime_simulated"
    "${TEST_BIN_DIR}/test_probe_runtime_integration"
    "${TEST_BIN_DIR}/test_async_halo_opencl"
)
if [[ "${build_examples}" -eq 1 ]]; then
    required_bins+=("${example_bins[@]}")
fi

for bin_path in "${required_bins[@]}"; do
    if [[ ! -x "${bin_path}" ]]; then
        echo "ERROR: Missing expected binary after build: ${bin_path}" >&2
        exit 1
    fi
done

echo "=== [Colab Build] All Pre-Cluster Validation targets built successfully ==="
exit 0
