#!/usr/bin/env bash
#----------------------------------------------------------------------------
# Submits again the dynamic configurations (dynamic_threshold and
# dynamic_profiled) of every benchmark in the scenarios n3, n2 and n1, in this
# order, one job per scenario and benchmark, 10 runs per configuration.
#
# The results go to a separate directory, so results/paper is not changed:
#   $OUT_DIR/<bench>/double/<scenario>/<dynamic_threshold|dynamic_profiled>/
#
# The migration profiles of results/paper/profiles are copied to
# $OUT_DIR/profiles, so the jobs use the same cost model as the paper runs
# (a missing profile is measured by the job).
#
# Run from the HARMONY directory:
#   scripts/pbs/submit_dynamic.sh                     # submit every job
#   DRY_RUN=1 scripts/pbs/submit_dynamic.sh           # only print the qsub commands
#   SCENARIOS="n2" BENCHES="cardiac" scripts/pbs/submit_dynamic.sh
#
# Variables:
#   OUT_DIR    results directory              (results/paper_dynamic)
#   SCENARIOS  scenarios, in submission order  (n3 n2 n1)
#   BENCHES    benchmarks                      (his ocean lu map cardiac)
#   RUNS       runs per configuration          (10)
#   DRY_RUN    1 = print the commands only     (0)
#----------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

OUT_DIR=${OUT_DIR:-results/paper_dynamic}
SCENARIOS=${SCENARIOS:-"n3 n2 n1"}
BENCHES=${BENCHES:-"his ocean lu map cardiac"}
RUNS=${RUNS:-10}
DRY_RUN=${DRY_RUN:-0}
CONFIGS="dynamic_threshold:dynamic_profiled"

mkdir -p "$OUT_DIR/profiles"
for scenario in $SCENARIOS; do
    src="results/paper/profiles/$scenario.txt"
    if [ -s "$src" ] && [ ! -s "$OUT_DIR/profiles/$scenario.txt" ]; then
        cp "$src" "$OUT_DIR/profiles/$scenario.txt"
    fi
done

for scenario in $SCENARIOS; do
    job="scripts/pbs/paper_$scenario.pbs"
    [ -f "$job" ] || { echo "error: $job not found" >&2; exit 1; }
    for bench in $BENCHES; do
        cmd=(qsub -N "HARMONY_dyn_${scenario}_${bench}"
             -v "BENCHES=$bench,CONFIGS=$CONFIGS,RUNS=$RUNS,OUT_DIR=$OUT_DIR" "$job")
        if [ "$DRY_RUN" = "1" ]; then
            echo "${cmd[*]}"
        else
            printf '%s: ' "$scenario $bench"
            "${cmd[@]}"
        fi
    done
done
