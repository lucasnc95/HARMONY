#!/usr/bin/env bash
# Local PBS Runner: executes unmodified .pbs batch scripts synchronously
# without a PBS scheduler daemon, using standard qsub command-line options.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: qsub_local.sh [options] <script.pbs>

Options:
  -v <list>           Comma-separated VAR=VALUE or bare VAR entries to export.
                      May be repeated. Bare VAR inherits from caller env if set.
  -N <name>           Override job name (else #PBS -N, else script basename).
  -o <path>           Override output log file or directory path
                      (else #PBS -o, else <job_name>.o<job_id> in PBS_O_WORKDIR).
  -j <mode>           Join mode (oe, eo, n). Output is always combined live.
  -l <resource>       Override #PBS -l resource spec (select=..., walltime=...).
                      May be repeated.
  --enforce-walltime  Enforce walltime via timeout (ignored by default).
  -h, --help          Show this help message and exit.
  --                  End of options; next argument is the script path.
EOF
}

die() {
    echo "qsub_local: error: $*" >&2
    exit 2
}

tmp_nodefile=""
cleanup() {
    if [ -n "$tmp_nodefile" ] && [ -e "$tmp_nodefile" ]; then
        rm -f "$tmp_nodefile"
    fi
}
trap cleanup EXIT

strip_outer_quotes() {
    local s="$1"
    if [[ "$s" == \"*\" && ${#s} -ge 2 ]]; then
        s="${s#\"}"
        s="${s%\"}"
    elif [[ "$s" == \'*\' && ${#s} -ge 2 ]]; then
        s="${s#\'}"
        s="${s%\'}"
    fi
    printf '%s' "$s"
}

trim_ws() {
    local s="$1"
    s="${s#"${s%%[![:space:]]*}"}"
    s="${s%"${s##*[![:space:]]}"}"
    printf '%s' "$s"
}

directive_job_name=""
directive_job_name_set=0
directive_log_path=""
directive_log_path_set=0
directive_join_mode=""
directive_select=""
directive_select_set=0
directive_walltime=""
directive_walltime_set=0

cli_job_name=""
cli_job_name_set=0
cli_log_path=""
cli_log_path_set=0
cli_join_mode=""
cli_select=""
cli_select_set=0
cli_walltime=""
cli_walltime_set=0

cli_v_args=()
cli_l_args=()
enforce_walltime=0
script_path=""

record_resource() {
    local spec="$1"
    local scope="$2"
    local rest="$spec"
    local item
    local key val

    while :; do
        if [[ "$rest" == *,* ]]; then
            item="${rest%%,*}"
            rest="${rest#*,}"
            local more=1
        else
            item="$rest"
            local more=0
        fi

        item="$(trim_ws "$item")"
        if [[ "$item" == *=* ]]; then
            key="$(trim_ws "${item%%=*}")"
            val="$(strip_outer_quotes "$(trim_ws "${item#*=}")")"
            case "$key" in
                select)
                    if [ "$scope" = "cli" ]; then
                        cli_select="$val"
                        cli_select_set=1
                    else
                        directive_select="$val"
                        directive_select_set=1
                    fi
                    ;;
                walltime)
                    if [ "$scope" = "cli" ]; then
                        cli_walltime="$val"
                        cli_walltime_set=1
                    else
                        directive_walltime="$val"
                        directive_walltime_set=1
                    fi
                    ;;
                *)
                    ;;
            esac
        fi

        if [ "$more" -eq 0 ]; then
            break
        fi
    done
}

# Parse command-line options.
while [ $# -gt 0 ]; do
    arg="$1"
    case "$arg" in
        -h|--help)
            usage
            exit 0
            ;;
        --enforce-walltime)
            enforce_walltime=1
            shift
            ;;
        --)
            shift
            if [ $# -lt 1 ]; then
                die "missing script path after --"
            fi
            script_path="$1"
            shift
            if [ $# -gt 0 ]; then
                die "unexpected extra arguments: $*"
            fi
            break
            ;;
        -v)
            [ $# -ge 2 ] || die "option -v requires an argument"
            cli_v_args+=("$2")
            shift 2
            ;;
        -v?*)
            cli_v_args+=("${arg#-v}")
            shift
            ;;
        -N)
            [ $# -ge 2 ] || die "option -N requires an argument"
            cli_job_name="$2"
            cli_job_name_set=1
            shift 2
            ;;
        -N?*)
            cli_job_name="${arg#-N}"
            cli_job_name_set=1
            shift
            ;;
        -o)
            [ $# -ge 2 ] || die "option -o requires an argument"
            cli_log_path="$2"
            cli_log_path_set=1
            shift 2
            ;;
        -o?*)
            cli_log_path="${arg#-o}"
            cli_log_path_set=1
            shift
            ;;
        -j)
            [ $# -ge 2 ] || die "option -j requires an argument"
            cli_join_mode="$2"
            shift 2
            ;;
        -j?*)
            cli_join_mode="${arg#-j}"
            shift
            ;;
        -l)
            [ $# -ge 2 ] || die "option -l requires an argument"
            cli_l_args+=("$2")
            shift 2
            ;;
        -l?*)
            cli_l_args+=("${arg#-l}")
            shift
            ;;
        -*)
            die "unknown option: $arg"
            ;;
        *)
            script_path="$arg"
            shift
            if [ $# -gt 0 ]; then
                die "unexpected extra arguments: $*"
            fi
            break
            ;;
    esac
done

[ -n "$script_path" ] || die "missing PBS script path"
[ -f "$script_path" ] || die "script not found: $script_path"

script_dir="$(cd "$(dirname "$script_path")" && pwd)"
script_abs="${script_dir}/$(basename "$script_path")"

# Tokenize a #PBS directive argument string, preserving simple quotes.
parse_pbs_directive() {
    local raw="$1"
    local -a toks=()
    local i=0
    local len=${#raw}
    local ch quote tok

    while [ "$i" -lt "$len" ]; do
        ch="${raw:$i:1}"
        while [ "$i" -lt "$len" ] && [[ "$ch" =~ [[:space:]] ]]; do
            i=$((i + 1))
            ch="${raw:$i:1}"
        done
        [ "$i" -lt "$len" ] || break

        tok=""
        while [ "$i" -lt "$len" ]; do
            ch="${raw:$i:1}"
            if [[ "$ch" =~ [[:space:]] ]]; then
                break
            elif [ "$ch" = '"' ] || [ "$ch" = "'" ]; then
                quote="$ch"
                i=$((i + 1))
                while [ "$i" -lt "$len" ]; do
                    ch="${raw:$i:1}"
                    if [ "$ch" = "$quote" ]; then
                        i=$((i + 1))
                        break
                    fi
                    tok+="$ch"
                    i=$((i + 1))
                done
            else
                tok+="$ch"
                i=$((i + 1))
            fi
        done
        toks+=("$tok")
    done

    local idx=0
    local count=${#toks[@]}
    while [ "$idx" -lt "$count" ]; do
        local t="${toks[$idx]}"
        case "$t" in
            -N)
                if [ $((idx + 1)) -lt "$count" ]; then
                    directive_job_name="${toks[$((idx + 1))]}"
                    directive_job_name_set=1
                    idx=$((idx + 2))
                else
                    break
                fi
                ;;
            -N?*)
                directive_job_name="${t#-N}"
                directive_job_name_set=1
                idx=$((idx + 1))
                ;;
            -o)
                if [ $((idx + 1)) -lt "$count" ]; then
                    directive_log_path="${toks[$((idx + 1))]}"
                    directive_log_path_set=1
                    idx=$((idx + 2))
                else
                    break
                fi
                ;;
            -o?*)
                directive_log_path="${t#-o}"
                directive_log_path_set=1
                idx=$((idx + 1))
                ;;
            -j)
                if [ $((idx + 1)) -lt "$count" ]; then
                    directive_join_mode="${toks[$((idx + 1))]}"
                    idx=$((idx + 2))
                else
                    break
                fi
                ;;
            -j?*)
                directive_join_mode="${t#-j}"
                idx=$((idx + 1))
                ;;
            -l)
                if [ $((idx + 1)) -lt "$count" ]; then
                    record_resource "${toks[$((idx + 1))]}" "directive"
                    idx=$((idx + 2))
                else
                    break
                fi
                ;;
            -l?*)
                record_resource "${t#-l}" "directive"
                idx=$((idx + 1))
                ;;
            *)
                idx=$((idx + 1))
                ;;
        esac
    done
}

# Scan #PBS directives from the script header; stop at first non-empty,
# non-comment executable line (matching PBS behavior).
while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    if [[ "$line" =~ ^[[:space:]]*$ ]]; then
        continue
    elif [[ "$line" =~ ^[[:space:]]*#PBS[[:space:]]+(.*)$ ]]; then
        parse_pbs_directive "${BASH_REMATCH[1]}"
    elif [[ "$line" =~ ^[[:space:]]*# ]]; then
        continue
    else
        break
    fi
done < "$script_abs"

# Apply CLI -l overrides after header directives.
for l_arg in "${cli_l_args[@]+"${cli_l_args[@]}"}"; do
    record_resource "$l_arg" "cli"
done

# Validate join mode when specified.
effective_join_mode="${cli_join_mode:-$directive_join_mode}"
if [ -n "$effective_join_mode" ]; then
    case "$effective_join_mode" in
        oe|eo|n) ;;
        *) die "unsupported -j mode: $effective_join_mode (expected oe, eo, or n)" ;;
    esac
fi

# Compute effective select spec and NP.
if [ "$cli_select_set" -eq 1 ]; then
    effective_select="$cli_select"
    effective_select_set=1
elif [ "$directive_select_set" -eq 1 ]; then
    effective_select="$directive_select"
    effective_select_set=1
else
    effective_select=""
    effective_select_set=0
fi

compute_np() {
    local spec="$1"
    local rest="$spec"
    local total=0
    local chunk more first count attrs attr_rest part m

    [ -n "$spec" ] || die "empty select= specification"

    while :; do
        if [[ "$rest" == *+* ]]; then
            chunk="${rest%%+*}"
            rest="${rest#*+}"
            more=1
        else
            chunk="$rest"
            more=0
        fi

        chunk="$(trim_ws "$chunk")"
        [ -n "$chunk" ] || die "malformed select= chunk in '$spec'"

        first="${chunk%%:*}"
        if [[ "$first" == *=* ]]; then
            count=1
            attrs="$chunk"
        elif [[ "$first" =~ ^[0-9]+$ ]]; then
            count="$first"
            if [[ "$chunk" == *:* ]]; then
                attrs="${chunk#*:}"
            else
                attrs=""
            fi
        else
            die "malformed chunk count '$first' in select='$spec'"
        fi

        local mpiprocs=1
        if [ -n "$attrs" ]; then
            attr_rest="$attrs"
            while :; do
                if [[ "$attr_rest" == *:* ]]; then
                    part="${attr_rest%%:*}"
                    attr_rest="${attr_rest#*:}"
                    local attr_more=1
                else
                    part="$attr_rest"
                    local attr_more=0
                fi

                if [[ "$part" == mpiprocs=* ]]; then
                    m="${part#mpiprocs=}"
                    if ! [[ "$m" =~ ^[0-9]+$ ]]; then
                        die "malformed mpiprocs value '$m' in select='$spec'"
                    fi
                    mpiprocs="$m"
                fi

                if [ "$attr_more" -eq 0 ]; then
                    break
                fi
            done
        fi

        total=$(( total + (10#$count) * (10#$mpiprocs) ))

        if [ "$more" -eq 0 ]; then
            break
        fi
    done

    if [ "$total" -lt 1 ]; then
        die "computed MPI rank count NP=$total from select='$spec' (must be >= 1)"
    fi
    printf '%d' "$total"
}

if [ "$effective_select_set" -eq 1 ]; then
    np="$(compute_np "$effective_select")"
else
    np=1
fi

# Compute effective walltime (parsed only when --enforce-walltime is requested).
if [ "$cli_walltime_set" -eq 1 ]; then
    effective_walltime="$cli_walltime"
    effective_walltime_set=1
elif [ "$directive_walltime_set" -eq 1 ]; then
    effective_walltime="$directive_walltime"
    effective_walltime_set=1
else
    effective_walltime=""
    effective_walltime_set=0
fi

parse_walltime_seconds() {
    local wt="$1"
    local secs
    if [[ "$wt" =~ ^([0-9]+):([0-9]{1,2}):([0-9]{1,2})$ ]]; then
        secs=$(( 10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]} ))
    elif [[ "$wt" =~ ^([0-9]+):([0-9]{1,2})$ ]]; then
        secs=$(( 10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]} ))
    elif [[ "$wt" =~ ^[0-9]+$ ]]; then
        secs=$(( 10#$wt ))
    else
        die "malformed walltime '$wt' (expected HH:MM:SS, MM:SS, or integer seconds)"
    fi

    if [ "$secs" -lt 1 ]; then
        die "walltime must be >= 1 second (got '$wt')"
    fi
    printf '%d' "$secs"
}

walltime_s=0
if [ "$enforce_walltime" -eq 1 ] && [ "$effective_walltime_set" -eq 1 ]; then
    command -v timeout >/dev/null 2>&1 || die "'timeout' command is required for --enforce-walltime"
    walltime_s="$(parse_walltime_seconds "$effective_walltime")"
fi

# Resolve job name.
if [ "$cli_job_name_set" -eq 1 ]; then
    job_name="$cli_job_name"
elif [ "$directive_job_name_set" -eq 1 ]; then
    job_name="$directive_job_name"
else
    base_name="$(basename "$script_path")"
    job_name="${base_name%.pbs}"
fi

# Create temporary single-host PBS_NODEFILE with NP lines of localhost.
tmp_nodefile="$(mktemp "${TMPDIR:-/tmp}/harmony_pbs_nodefile.XXXXXX")"
for ((i = 0; i < np; i++)); do
    printf 'localhost\n' >> "$tmp_nodefile"
done

# Track effective job environment separately from qsub_local.sh's own shell namespace.
job_env_pbs_o_workdir="${PBS_O_WORKDIR:-$(pwd)}"
job_env_pbs_jobid="${PBS_JOBID:-local_$(date +%Y%m%d_%H%M%S)_$$}"
job_env_exports=(
    "PBS_O_WORKDIR=$job_env_pbs_o_workdir"
    "PBS_JOBID=$job_env_pbs_jobid"
)

saw_one_rank_per_node=0
saw_modules=0
saw_launcher=0

is_exported_var() {
    local decl
    decl="$(declare -p "$1" 2>/dev/null || true)"
    [[ "$decl" == declare\ -*x*\ * ]]
}

apply_v_list() {
    local rest="$1"
    local entry more key val
    while :; do
        if [[ "$rest" == *,* ]]; then
            entry="${rest%%,*}"
            rest="${rest#*,}"
            more=1
        else
            entry="$rest"
            more=0
        fi

        if [ -n "$entry" ]; then
            if [[ "$entry" == *=* ]]; then
                key="${entry%%=*}"
                val="${entry#*=}"
                if ! [[ "$key" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]; then
                    die "invalid variable name '$key' in -v"
                fi
                job_env_exports+=("$key=$val")
                case "$key" in
                    PBS_O_WORKDIR) job_env_pbs_o_workdir="$val" ;;
                    PBS_JOBID) job_env_pbs_jobid="$val" ;;
                    ONE_RANK_PER_NODE) saw_one_rank_per_node=1 ;;
                    MODULES) saw_modules=1 ;;
                    LAUNCHER) saw_launcher=1 ;;
                esac
            else
                key="$entry"
                if ! [[ "$key" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]]; then
                    die "invalid variable name '$key' in -v"
                fi
                if is_exported_var "$key"; then
                    case "$key" in
                        ONE_RANK_PER_NODE) saw_one_rank_per_node=1 ;;
                        MODULES) saw_modules=1 ;;
                        LAUNCHER) saw_launcher=1 ;;
                    esac
                fi
            fi
        fi

        if [ "$more" -eq 0 ]; then
            break
        fi
    done
}

for v_arg in "${cli_v_args[@]+"${cli_v_args[@]}"}"; do
    apply_v_list "$v_arg"
done

job_env_exports+=(
    "PBS_NODEFILE=$tmp_nodefile"
    "PBS_JOBNAME=$job_name"
)

if [ "$saw_one_rank_per_node" -eq 0 ]; then
    job_env_exports+=("ONE_RANK_PER_NODE=0")
fi

if [ "$saw_modules" -eq 0 ]; then
    job_env_exports+=("MODULES=")
fi

if [ "$saw_launcher" -eq 0 ] && [ -z "${LAUNCHER:-}" ]; then
    if [ "$(id -u)" -eq 0 ]; then
        job_env_exports+=("LAUNCHER=mpirun --allow-run-as-root --oversubscribe -np $np")
    else
        job_env_exports+=("LAUNCHER=mpirun --oversubscribe -np $np")
    fi
fi

# Resolve log output path relative to PBS_O_WORKDIR when relative.
if [ "$cli_log_path_set" -eq 1 ]; then
    log_raw="$cli_log_path"
elif [ "$directive_log_path_set" -eq 1 ]; then
    log_raw="$directive_log_path"
else
    log_raw="${job_name}.o${job_env_pbs_jobid}"
fi

if [[ "$log_raw" != /* ]]; then
    log_path="${job_env_pbs_o_workdir}/${log_raw}"
else
    log_path="$log_raw"
fi

if [[ "$log_path" == */ ]] || [ -d "$log_path" ]; then
    mkdir -p "$log_path"
    log_path="${log_path%/}/${job_name}.o${job_env_pbs_jobid}"
else
    mkdir -p "$(dirname "$log_path")"
fi

cmd=(env "${job_env_exports[@]}" bash "$script_abs")
if [ "$enforce_walltime" -eq 1 ] && [ "$effective_walltime_set" -eq 1 ]; then
    cmd=(timeout "${walltime_s}s" "${cmd[@]}")
fi

set +e
"${cmd[@]}" 2>&1 | tee "$log_path"
pipe_rc=("${PIPESTATUS[@]}")
job_rc="${pipe_rc[0]}"
tee_rc="${pipe_rc[1]}"
if [ "$job_rc" -ne 0 ]; then
    exit "$job_rc"
fi
exit "$tee_rc"
