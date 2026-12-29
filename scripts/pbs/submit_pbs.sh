#!/usr/bin/env bash
#----------------------------------------------------------------------------
# Dynamic PBS submission helper for HARMONY.
#
# Because `#PBS -l select=...` directives do NOT expand `qsub -v` variables,
# this wrapper constructs `-l select=...` and `-l place=...` at submission
# time and invokes `qsub` (or `QSUB_BIN`, e.g. `scripts/pbs/qsub_local.sh`).
#
# Usage:
#   scripts/pbs/submit_pbs.sh [options] <script.pbs> [-- <extra qsub args...>]
#
# Examples:
#   # Override nodes dynamically with per-host defaults (dry run first):
#   HOSTS="node-a,node-b" NCPUS=16 NGPUS=1 MEM=16gb MPIPROCS=1 PLACE=scatter \
#     scripts/pbs/submit_pbs.sh --dry-run scripts/pbs/paper_n2.pbs
#
#   # Asymmetric 3+3+2 allocation including a specific vnode:
#   scripts/pbs/submit_pbs.sh --dry-run \
#     --hosts "node-a:mpiprocs=3:mem=28gb,node-b:mpiprocs=3:mem=6gb,node-c[0]:mpiprocs=2:mem=32gb" \
#     --ncpus 16 --ngpus 1 --place scatter \
#     --var "BENCH_SCALES=medium,BENCH_NPS=2 4 8" \
#     scripts/pbs/job_harmony_balance_modes.pbs
#
#   # Pass a complete PBS select expression verbatim:
#   SELECT="1:host=node-x:ncpus=8:ngpus=1:mpiprocs=1+1:host=node-y:ncpus=8:ngpus=1:mpiprocs=1" \
#     PLACE=scatter scripts/pbs/submit_pbs.sh --dry-run scripts/pbs/paper_n2.pbs
#
#   # Request anonymous chunks without pinning hostnames:
#   scripts/pbs/submit_pbs.sh --chunks 2 --ncpus 8 --ngpus 1 --mpiprocs 1 \
#     --place scatter scripts/pbs/paper_n2.pbs
#
# Options (also configurable via environment variables):
#   --hosts <list>     HOSTS     Comma/space-separated hosts or vnodes. Each item:
#                                  <host>                  -> 1:host=<host>:<res>
#                                  <host>[<idx>]           -> 1:vnode=<host>[<idx>]:<res>
#                                  <host>:<k=v[:k=v...]>   -> per-chunk overrides
#   --select <spec>    SELECT    Verbatim value for `-l select=<spec>`.
#   --chunks <n>       CHUNKS    Anonymous chunk count (when HOSTS/SELECT unset).
#   --ncpus <n>        NCPUS     Default `ncpus=<n>` per chunk.
#   --ngpus <n>        NGPUS     Default `ngpus=<n>` per chunk.
#   --mem <size>       MEM       Default `mem=<size>` per chunk.
#   --mpiprocs <n>     MPIPROCS  Default `mpiprocs=<n>` per chunk.
#   --place <policy>   PLACE     Value for `-l place=<policy>` (e.g. scatter, free).
#   --walltime <time>  WALLTIME  Value for `-l walltime=<time>`.
#   --name <job>       JOB_NAME  Value for `-N <job>`.
#   -v, --var <list>   QSUB_VARS Forwarded to `qsub -v <list>` (repeatable).
#   --qsub <bin>       QSUB_BIN  Submission command (default: qsub).
#   --dry-run          DRY_RUN=1 Print the final command and exit 0.
#   -h, --help                   Show this help message and exit.
#----------------------------------------------------------------------------
set -euo pipefail

usage() {
    sed -n '2,47p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
    echo "submit_pbs: error: $*" >&2
    exit 2
}

trim_ws() {
    local s="$1"
    s="${s#"${s%%[![:space:]]*}"}"
    s="${s%"${s##*[![:space:]]}"}"
    printf '%s' "$s"
}

hosts="${HOSTS:-}"
select_spec="${SELECT:-}"
chunks="${CHUNKS:-}"
ncpus="${NCPUS:-}"
ngpus="${NGPUS:-}"
mem="${MEM:-}"
mpiprocs="${MPIPROCS:-}"
place="${PLACE:-}"
walltime="${WALLTIME:-}"
job_name="${JOB_NAME:-}"
qsub_bin="${QSUB_BIN:-qsub}"
dry_run="${DRY_RUN:-0}"
declare -a qsub_vars=()
if [[ -n "${QSUB_VARS:-}" ]]; then
    qsub_vars+=("$QSUB_VARS")
fi
declare -a extra_qsub_args=()
script_path=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --hosts)
            [[ $# -ge 2 ]] || die "--hosts requires an argument"
            hosts="$2"; shift 2 ;;
        --select)
            [[ $# -ge 2 ]] || die "--select requires an argument"
            select_spec="$2"; shift 2 ;;
        --chunks)
            [[ $# -ge 2 ]] || die "--chunks requires an argument"
            chunks="$2"; shift 2 ;;
        --ncpus)
            [[ $# -ge 2 ]] || die "--ncpus requires an argument"
            ncpus="$2"; shift 2 ;;
        --ngpus)
            [[ $# -ge 2 ]] || die "--ngpus requires an argument"
            ngpus="$2"; shift 2 ;;
        --mem)
            [[ $# -ge 2 ]] || die "--mem requires an argument"
            mem="$2"; shift 2 ;;
        --mpiprocs)
            [[ $# -ge 2 ]] || die "--mpiprocs requires an argument"
            mpiprocs="$2"; shift 2 ;;
        --place)
            [[ $# -ge 2 ]] || die "--place requires an argument"
            place="$2"; shift 2 ;;
        --walltime)
            [[ $# -ge 2 ]] || die "--walltime requires an argument"
            walltime="$2"; shift 2 ;;
        --name|-N)
            [[ $# -ge 2 ]] || die "$1 requires an argument"
            job_name="$2"; shift 2 ;;
        -v|--var)
            [[ $# -ge 2 ]] || die "$1 requires an argument"
            qsub_vars+=("$2"); shift 2 ;;
        --qsub)
            [[ $# -ge 2 ]] || die "--qsub requires an argument"
            qsub_bin="$2"; shift 2 ;;
        --dry-run)
            dry_run=1; shift ;;
        --)
            shift
            extra_qsub_args+=("$@")
            break
            ;;
        -*)
            die "unknown option '$1' (pass extra qsub options after '--')"
            ;;
        *)
            if [[ -z "$script_path" ]]; then
                script_path="$1"
                shift
            else
                die "unexpected positional argument '$1' (script already set to '$script_path')"
            fi
            ;;
    esac
done

[[ -n "$script_path" ]] || die "missing PBS script path (see --help)"
[[ -f "$script_path" ]] || die "PBS script not found: $script_path"

# Reject conflicting allocation selectors.
selectors_set=0
[[ -n "$select_spec" ]] && selectors_set=$((selectors_set + 1))
[[ -n "$hosts" ]] && selectors_set=$((selectors_set + 1))
[[ -n "$chunks" ]] && selectors_set=$((selectors_set + 1))
if [[ "$selectors_set" -gt 1 ]]; then
    die "specify at most one of SELECT/--select, HOSTS/--hosts, or CHUNKS/--chunks"
fi

# Validate numeric resource fields when provided.
if [[ -n "$chunks" ]] && ! [[ "$chunks" =~ ^[1-9][0-9]*$ ]]; then
    die "CHUNKS must be a positive integer, got '$chunks'"
fi
if [[ -n "$ncpus" ]] && ! [[ "$ncpus" =~ ^[1-9][0-9]*$ ]]; then
    die "NCPUS must be a positive integer, got '$ncpus'"
fi
if [[ -n "$ngpus" ]] && ! [[ "$ngpus" =~ ^[0-9]+$ ]]; then
    die "NGPUS must be a non-negative integer, got '$ngpus'"
fi
if [[ -n "$mpiprocs" ]] && ! [[ "$mpiprocs" =~ ^[0-9]+$ ]]; then
    die "MPIPROCS must be a non-negative integer, got '$mpiprocs'"
fi

build_chunk_resources() {
    local c_ncpus="$1" c_ngpus="$2" c_mem="$3" c_mpiprocs="$4"
    shift 4
    local parts=()
    [[ -n "$c_ncpus" ]] && parts+=("ncpus=$c_ncpus")
    [[ -n "$c_ngpus" ]] && parts+=("ngpus=$c_ngpus")
    [[ -n "$c_mem" ]] && parts+=("mem=$c_mem")
    [[ -n "$c_mpiprocs" ]] && parts+=("mpiprocs=$c_mpiprocs")
    local extra
    for extra in "$@"; do
        [[ -n "$extra" ]] && parts+=("$extra")
    done
    local joined=""
    local p
    for p in "${parts[@]}"; do
        if [[ -z "$joined" ]]; then
            joined="$p"
        else
            joined="${joined}:${p}"
        fi
    done
    printf '%s' "$joined"
}

computed_select=""
if [[ -n "$select_spec" ]]; then
    computed_select="$select_spec"
elif [[ -n "$hosts" ]]; then
    # Split on commas or whitespace, preserving empty-item errors.
    normalized_hosts="${hosts//,/ }"
    raw_items=()
    read -r -a raw_items <<< "$normalized_hosts"
    [[ ${#raw_items[@]} -gt 0 ]] || die "HOSTS must list at least one host or vnode"

    chunk_specs=()
    for item in "${raw_items[@]}"; do
        item="$(trim_ws "$item")"
        [[ -n "$item" ]] || continue

        # Split "<target>[:k=v[:k=v...]]"
        target="${item%%:*}"
        rest=""
        if [[ "$item" == *:* ]]; then
            rest="${item#*:}"
        fi
        [[ -n "$target" ]] || die "empty host name in HOSTS entry '$item'"

        c_ncpus="$ncpus"
        c_ngpus="$ngpus"
        c_mem="$mem"
        c_mpiprocs="$mpiprocs"
        c_extras=()

        if [[ -n "$rest" ]]; then
            IFS=':' read -r -a kv_list <<< "$rest"
            for kv in "${kv_list[@]}"; do
                [[ -n "$kv" ]] || die "empty resource override in HOSTS entry '$item'"
                [[ "$kv" == *=* ]] || die "expected key=value in HOSTS entry '$item', got '$kv'"
                k="${kv%%=*}"
                v="${kv#*=}"
                [[ -n "$k" && -n "$v" ]] || die "invalid key=value '$kv' in HOSTS entry '$item'"
                case "$k" in
                    ncpus) c_ncpus="$v" ;;
                    ngpus) c_ngpus="$v" ;;
                    mem) c_mem="$v" ;;
                    mpiprocs) c_mpiprocs="$v" ;;
                    *) c_extras+=("$kv") ;;
                esac
            done
        fi

        if [[ "$target" == *=* ]]; then
            head="1:${target}"
        elif [[ "$target" == *"["*"]" ]]; then
            head="1:vnode=${target}"
        else
            head="1:host=${target}"
        fi

        res="$(build_chunk_resources "$c_ncpus" "$c_ngpus" "$c_mem" "$c_mpiprocs" ${c_extras[@]+"${c_extras[@]}"})"
        if [[ -n "$res" ]]; then
            chunk_specs+=("${head}:${res}")
        else
            chunk_specs+=("$head")
        fi
    done
    [[ ${#chunk_specs[@]} -gt 0 ]] || die "HOSTS must list at least one host or vnode"

    for cs in "${chunk_specs[@]}"; do
        if [[ -z "$computed_select" ]]; then
            computed_select="$cs"
        else
            computed_select="${computed_select}+${cs}"
        fi
    done
elif [[ -n "$chunks" ]]; then
    res="$(build_chunk_resources "$ncpus" "$ngpus" "$mem" "$mpiprocs")"
    if [[ -n "$res" ]]; then
        computed_select="${chunks}:${res}"
    else
        computed_select="${chunks}"
    fi
elif [[ -n "$ncpus" || -n "$ngpus" || -n "$mem" || -n "$mpiprocs" ]]; then
    die "resource options (NCPUS/NGPUS/MEM/MPIPROCS) require HOSTS or CHUNKS (or use SELECT)"
fi

cmd=("$qsub_bin")
[[ -n "$job_name" ]] && cmd+=(-N "$job_name")
[[ -n "$walltime" ]] && cmd+=(-l "walltime=$walltime")
[[ -n "$computed_select" ]] && cmd+=(-l "select=$computed_select")
[[ -n "$place" ]] && cmd+=(-l "place=$place")
for v in ${qsub_vars[@]+"${qsub_vars[@]}"}; do
    cmd+=(-v "$v")
done
if [[ ${#extra_qsub_args[@]} -gt 0 ]]; then
    cmd+=("${extra_qsub_args[@]}")
fi
cmd+=("$script_path")

if [[ "$dry_run" == "1" ]]; then
    out=""
    for tok in "${cmd[@]}"; do
        printf -v qtok '%q' "$tok"
        if [[ -z "$out" ]]; then
            out="$qtok"
        else
            out="${out} ${qtok}"
        fi
    done
    printf '%s\n' "$out"
    exit 0
fi

exec "${cmd[@]}"
