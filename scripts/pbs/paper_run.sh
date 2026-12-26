#!/usr/bin/env bash
# Paper tests of one scenario. Sourced by paper_<scenario>.pbs after
# SCENARIO is set:
#
#   SCENARIO=n2
#   source "$HARMONY_ROOT/scripts/pbs/paper_run.sh"
#   paper_main
#
# Configurations (CONFIGS; default: gpu for gpu1, the other five otherwise):
#   gpu                GPU only, no balancing
#   off                every device, equal division, no balancing
#   static_threshold   one balancing attempt at iteration INTERVAL; applied if
#                      the division changes by at least THRESHOLD
#   static_profiled    one balancing attempt at iteration INTERVAL; applied if
#                      the time saved exceeds the migration cost
#   dynamic_threshold  balancing attempts at every multiple of INTERVAL
#   dynamic_profiled   balancing attempts at every multiple of INTERVAL
#   adaptive           adaptive balancing with warm-up probe at iteration WARMUP
# Configurations with balancing also have a warm-up probe at iteration WARMUP.
#
# Variables (qsub -v; lists separated by ':' or spaces):
#   BENCHES      benchmarks              (his:ocean:lu:map:cardiac)
#   PRECISIONS   precisions              (double)
#   CONFIGS      configurations          (see above)
#   RUNS         runs per configuration  (10)
#   WARMUP       warm-up probe iteration (10)
#   INTERVAL     balancing interval      (10 % of the iterations)
#   THRESHOLD    threshold strategies    (0.01)
#   LENGTH       iterations, or ms for cardiac (paper_cases.sh)
#   CPU_HOST_CORES  cores of each CPU device left to the MPI process (1)
#   HALO_SYNC    overlap | local | global (overlap)
#   OUT_DIR      results directory       (results/paper)
#   CHECK        1 = run CHECK_ITERATIONS of each benchmark before measured runs (0)
#   CHECK_ITERATIONS  iterations used when CHECK=1 (20)
#   MONITOR      1 = record GPU state and node load during each run (1)
#   STATS        periodic HARMONY statistics: iterations between prints, or a
#                percentage of the iterations (e.g. 10%); empty = only the summary
#
# Results: $OUT_DIR/<bench>/<precision>/<scenario>/<config>/
#   info.txt            command, nodes and schedule
#   timings.txt         wall time of each run, one per line
#   run_<N>.log         HARMONY log of run N
#   report_run<N>.csv   timing report of run N (CSV)
#   report_run<N>.json  execution report of run N (input of tools/harmony_plot.py)
#   monitor_run<N>_<host>_cpu.csv    CPU use of the node and of the program, every 2 s
#   monitor_run<N>_<host>_gpu.csv    GPU state, every 2 s
#   monitor_run<N>_<host>_procs.txt  busiest processes of the node, every 15 s
# Statistics: scripts/pbs/paper_stats.sh $OUT_DIR

: "${SCENARIO:?SCENARIO must be set (gpu1, n1, n2 or n3)}"

# shellcheck disable=SC1091
source "${PAPER_CASES_FILE:-$HARMONY_ROOT/scripts/pbs/paper_cases.sh}"

BENCHES=${BENCHES:-$PAPER_BENCHMARKS}
BENCHES=${BENCHES//:/ }
PRECISIONS=${PRECISIONS:-double}
PRECISIONS=${PRECISIONS//:/ }
if [ "$SCENARIO" = "gpu1" ]; then
    CONFIGS=${CONFIGS:-gpu}
else
    CONFIGS=${CONFIGS:-"off static_threshold static_profiled dynamic_threshold dynamic_profiled"}
fi
CONFIGS=${CONFIGS//:/ }
RUNS=${RUNS:-10}
WARMUP=${WARMUP:-10}
THRESHOLD=${THRESHOLD:-0.01}
CPU_HOST_CORES=${CPU_HOST_CORES:-1}
HALO_SYNC=${HALO_SYNC:-overlap}
OUT_DIR=${OUT_DIR:-results/paper}
CHECK=${CHECK:-0}
CHECK_ITERATIONS=${CHECK_ITERATIONS:-20}
MONITOR=${MONITOR:-1}
STATS=${STATS:-}
WRAPPER="$HARMONY_ROOT/scripts/pbs/rank_wrapper.sh"
PROFILE="$OUT_DIR/profiles/${SCENARIO}.txt"

# paper_config_args <config> <warmup> <interval>: device and balancing options
paper_config_args() {
    local schedule="--balance-warmup $2 --rebalance-interval $3"
    local all="--device all --cpu-host-cores $CPU_HOST_CORES"
    case "$1" in
        gpu)               echo "--device gpu --balance-mode off" ;;
        off)               echo "$all --balance-mode off" ;;
        static_threshold)  echo "$all --balance-mode static --balance-strategy threshold --rebalance-threshold $THRESHOLD $schedule" ;;
        static_profiled)   echo "$all --balance-mode static --balance-strategy profiled $schedule" ;;
        dynamic_threshold) echo "$all --balance-mode dynamic --balance-strategy threshold --rebalance-threshold $THRESHOLD $schedule" ;;
        dynamic_profiled)  echo "$all --balance-mode dynamic --balance-strategy profiled $schedule" ;;
        adaptive)          echo "$all --balance-mode adaptive --balance-warmup $2" ;;
        *) echo "unknown configuration '$1'" >&2; return 1 ;;
    esac
}

# paper_prepare: GPU check of every rank and migration profile of the scenario.
paper_prepare() {
    echo "Rank check (CPUs, memory and GPUs of each rank):"
    if ! run_mpi bash "$WRAPPER" --check-gpus -- true < /dev/null; then
        echo "error: GPU check failed; no test was run" >&2
        exit 3
    fi

    mkdir -p "$OUT_DIR/profiles"
    if [ ! -s "$PROFILE" ] && [ -s "results/paper/profiles/${SCENARIO}.txt" ]; then
        cp "results/paper/profiles/${SCENARIO}.txt" "$PROFILE"
    fi
    if [ ! -s "$PROFILE" ]; then
        echo "Migration profile: $PROFILE"
        run_mpi bash "$WRAPPER" -- "$HARMONY_ROOT/bin/migration_profiler" "$PROFILE" \
            < /dev/null > "$OUT_DIR/profiles/${SCENARIO}.log" 2>&1 \
            || echo "warning: migration profiler failed (see $OUT_DIR/profiles/${SCENARIO}.log)" >&2
    fi
}

# paper_check_length_option <benchmark> <iterations>: length flag for short check runs
paper_check_length_option() {
    case "$1" in
        cardiac)
            local ms
            ms=$(awk -v n="$2" 'BEGIN { printf "%g", n * 0.05 }')
            paper_length_option "$1" "$ms"
            ;;
        *)
            paper_length_option "$1" "$2"
            ;;
    esac
}

# paper_error_summary <log>: first error message of a failed run
paper_error_summary() {
    grep -h -m 1 -E '^error:|what\(\)' "$1" 2> /dev/null || echo "see $1"
}

# paper_check: short pre-execution check across every requested benchmark/precision/config.
paper_check() {
    echo ""
    echo "Check: $CHECK_ITERATIONS iterations of each benchmark (warm-up probe at $WARMUP)"
    local failed=0 bench precision config app problem length iterations interval check_length_opt args dir start
    for bench in $BENCHES; do
        app=$(paper_app "$bench")
        check_length_opt=$(paper_check_length_option "$bench" "$CHECK_ITERATIONS")
        for precision in $PRECISIONS; do
            problem=$(paper_problem "$bench" "$precision")
            length=${LENGTH:-$(paper_length "$bench" "$precision")}
            iterations=$(paper_iterations "$bench" "$length")
            interval=${INTERVAL:-$(( iterations / 10 > 0 ? iterations / 10 : 1 ))}
            for config in $CONFIGS; do
                args=$(paper_config_args "$config" "$WARMUP" "$interval")
                dir="$OUT_DIR/$bench/$precision/$SCENARIO/$config"
                mkdir -p "$dir"
                start=$SECONDS
                # shellcheck disable=SC2086
                if run_mpi "$app" $problem $check_length_opt --precision "$precision" $args \
                    --halo-sync "$HALO_SYNC" --profiling-file "$PROFILE" \
                    < /dev/null > "$dir/check.log" 2>&1; then
                    printf '  %-8s %-18s ok (%d s)\n' "$bench" "$config" $((SECONDS - start))
                else
                    printf '  %-8s %-18s FAILED: %s\n' "$bench" "$config" "$(paper_error_summary "$dir/check.log")"
                    failed=1
                fi
            done
        done
    done
    if [ "$failed" = "1" ]; then
        echo "error: a check failed; no measured run was started (see check.log in the result directories)" >&2
        exit 2
    fi
}

# paper_run <benchmark> <precision>: every configuration, RUNS runs each.
paper_run() {
    local bench=$1 precision=$2
    local app problem length length_option iterations interval
    app=$(paper_app "$bench")
    problem=$(paper_problem "$bench" "$precision")
    length=${LENGTH:-$(paper_length "$bench" "$precision")}
    length_option=$(paper_length_option "$bench" "$length")
    iterations=$(paper_iterations "$bench" "$length")
    interval=${INTERVAL:-$(( iterations / 10 > 0 ? iterations / 10 : 1 ))}
    local stats_args=""
    if [ -n "$STATS" ]; then
        local every=$STATS
        if [ "${STATS%\%}" != "$STATS" ]; then
            every=$(( iterations * ${STATS%\%} / 100 ))
            [ "$every" -lt 1 ] && every=1
        fi
        stats_args="--stats-interval $every"
    fi

    echo ""
    echo "$bench ($precision), scenario $SCENARIO: $iterations iterations, warm-up $WARMUP, interval $interval"

    local config args dir run status
    for config in $CONFIGS; do
        args=$(paper_config_args "$config" "$WARMUP" "$interval")
        dir="$OUT_DIR/$bench/$precision/$SCENARIO/$config"
        mkdir -p "$dir"
        : > "$dir/timings.txt"
        {
            echo "benchmark=$bench precision=$precision scenario=$SCENARIO config=$config"
            echo "nodes=$(sort -u "$PBS_NODEFILE" | tr '\n' ' ')"
            echo "iterations=$iterations warmup=$WARMUP interval=$interval threshold=$THRESHOLD runs=$RUNS stats=${STATS:-off}"
            echo "command=$app $problem $length_option --precision $precision $args $stats_args --halo-sync $HALO_SYNC"
            echo "started=$(date '+%F %T')"
        } > "$dir/info.txt"

        echo "  $config"
        for run in $(seq 1 "$RUNS"); do
            local monitor_args=()
            [ "$MONITOR" = "1" ] && monitor_args=("--monitor=$dir/monitor_run${run}")
            # < /dev/null: the launcher would otherwise read this script's input.
            # shellcheck disable=SC2086
            if run_mpi bash "$WRAPPER" ${monitor_args[@]+"${monitor_args[@]}"} -- \
                "$app" $problem $length_option --precision "$precision" $args $stats_args --halo-sync "$HALO_SYNC" \
                --profiling-file "$PROFILE" --timing-file "$dir/timings.txt" \
                --report-csv "$dir/report_run${run}.csv" \
                --execution-report "$dir/report_run${run}.json" \
                < /dev/null > "$dir/run_${run}.log" 2>&1; then
                status="$(tail -n 1 "$dir/timings.txt") s"
            else
                status="FAILED (see $dir/run_${run}.log)"
            fi
            echo "    run $run: $status"
        done
        echo "finished=$(date '+%F %T')" >> "$dir/info.txt"
    done
}

# paper_main: every benchmark and precision of the scenario.
paper_main() {
    paper_prepare
    if [ "$CHECK" = "1" ]; then
        paper_check
    fi
    local bench precision
    for bench in $BENCHES; do
        for precision in $PRECISIONS; do
            paper_run "$bench" "$precision"
        done
    done
}
