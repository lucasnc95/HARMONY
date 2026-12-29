#!/usr/bin/env bash
# Runs a program on one MPI rank, optionally checking the GPUs it sees and
# monitoring its node.
#
#   rank_wrapper.sh [--check-gpus] [--monitor=prefix] -- program [args...]
#
# --check-gpus  prints the CPUs this rank may use and the memory of the node,
#               lists the GPUs this rank sees (nvidia-smi -L) and fails if
#               any of them is a MIG instance (NVIDIA's OpenCL does not run
#               on MIG). Used once at the start of each job.
#
# --monitor=P   while the program runs, records on this node (local rank 0 only):
#                 P_<host>_cpu.csv    every 2 s: CPU use of the node (all cores:
#                                     total, user, system, iowait, busy cores),
#                                     load, memory, and CPU use, threads and
#                                     resident memory of the program (its
#                                     OpenCL CPU device runs in its threads;
#                                     process_cpu_pct = 100 per busy core)
#                 P_<host>_gpu.csv    GPU clocks, temperature, power, use and
#                                     throttle reasons every 2 s (nvidia-smi)
#                 P_<host>_procs.txt  every 15 s: load, the processes using the
#                                     most CPU (any user) and the GPU processes
#               to find other jobs/processes or throttling slowing the run down.

set -euo pipefail

check=0
monitor=""
while [ $# -gt 0 ]; do
    case "$1" in
        --check-gpus) check=1; shift ;;
        --monitor=*) monitor=${1#--monitor=}; shift ;;
        --) shift; break ;;
        *) break ;;
    esac
done

host=$(hostname -s)
if [ "$check" = "1" ]; then
    allowed=$(grep Cpus_allowed_list /proc/self/status | cut -f2)
    echo "[rank_wrapper] $host: CPUs allowed: $allowed ($(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) of $(nproc --all)), node RAM: $(awk '/MemTotal/ {printf "%.1f GiB", $2 / 1048576}' /proc/meminfo), available: $(awk '/MemAvailable/ {printf "%.1f GiB", $2 / 1048576}' /proc/meminfo)" >&2
    echo "[rank_wrapper] $host: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<all>}" >&2
fi

if [ "$check" = "1" ] && command -v nvidia-smi > /dev/null 2>&1; then
    gpus=$(nvidia-smi -L 2>&1 || true)
    while IFS= read -r line; do echo "[rank_wrapper] $host: $line" >&2; done <<< "$gpus"
    if grep -q 'MIG' <<< "$gpus"; then
        echo "[rank_wrapper] $host: ERROR: a MIG instance is visible; OpenCL cannot use it." >&2
        echo "[rank_wrapper] $host: ask PBS for a non-MIG GPU vnode (e.g., vnode=<host>[0]) or override with qsub -l select=... / scripts/pbs/submit_pbs.sh." >&2
        exit 3
    fi
fi

local_rank="${OMPI_COMM_WORLD_LOCAL_RANK:-${PMIX_LOCAL_RANK:-${PMI_LOCAL_RANK:-${MPI_LOCALRANKID:-${MV2_COMM_WORLD_LOCAL_RANK:-0}}}}}"

if [ -z "$monitor" ] || [ "$local_rank" != "0" ]; then
    exec "$@"
fi

monitors=()
if command -v nvidia-smi > /dev/null 2>&1; then
    select_gpu=()
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && select_gpu=(-i "$CUDA_VISIBLE_DEVICES")
    fields="timestamp,index,name,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used"
    # Throttle reasons: the field name depends on the driver version.
    for reasons in clocks_event_reasons.active clocks_throttle_reasons.active; do
        if nvidia-smi ${select_gpu[@]+"${select_gpu[@]}"} --query-gpu="$fields,$reasons" --format=csv,noheader > /dev/null 2>&1; then
            fields="$fields,$reasons"
            break
        fi
    done
    nvidia-smi ${select_gpu[@]+"${select_gpu[@]}"} --query-gpu="$fields" --format=csv -l 2 > "${monitor}_${host}_gpu.csv" 2>&1 &
    monitors+=($!)
fi
(
    while true; do
        echo "=== $(date '+%F %T')  load: $(cut -d' ' -f1-3 /proc/loadavg)"
        ps -eo pid,user,pcpu,pmem,etime,comm --sort=-pcpu | head -n 12
        if command -v nvidia-smi > /dev/null 2>&1; then
            echo "--- GPU processes (all GPUs of the node)"
            nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>&1
        fi
        sleep 15
    done
) > "${monitor}_${host}_procs.txt" 2>&1 &
monitors+=($!)

# cpu_monitor <pid>: one CSV line every 2 s (deltas of /proc/stat and
# /proc/<pid>/stat between two samples).
cpu_monitor() {
    local pid=$1 cores ticks page t0
    cores=$(nproc --all)
    ticks=$(getconf CLK_TCK)
    page=$(getconf PAGESIZE)
    t0=$(date +%s.%N)
    echo "timestamp,elapsed_s,node_cpu_pct,user_pct,system_pct,iowait_pct,busy_cores,cores,load1,mem_used_mib,mem_available_mib,process_cpu_pct,process_threads,process_rss_mib"
    local prev_node="" prev_proc="" prev_t=""
    while kill -0 "$pid" 2> /dev/null; do
        local now node proc
        now=$(date +%s.%N)
        node=$(awk '/^cpu / {print $2, $3, $4, $5, $6, $7, $8, $9}' /proc/stat)
        # Fields after the command name: utime=12, stime=13, threads=18, rss=22.
        proc=$(sed 's/^.*) //' "/proc/$pid/stat" 2> /dev/null | awk '{print $12 + $13, $18, $22}') || break
        if [ -n "$prev_t" ]; then
            awk -v stamp="$(date '+%F %T')" -v now="$now" -v t0="$t0" -v pt="$prev_t" -v n="$node" -v pn="$prev_node" -v p="$proc" \
                -v pp="$prev_proc" -v cores="$cores" -v ticks="$ticks" -v page="$page" \
                -v loadavg="$(cut -d' ' -f1 /proc/loadavg)" \
                -v mem="$(awk '/^MemTotal/ {t=$2} /^MemAvailable/ {a=$2} END {print t, a}' /proc/meminfo)" '
            BEGIN {
                split(n, c); split(pn, q); split(p, x); split(pp, y); split(mem, m)
                total = 0; for (i = 1; i <= 8; i++) total += c[i] - q[i]
                idle = (c[4] - q[4]) + (c[5] - q[5])
                if (total <= 0) total = 1
                dt = now - pt; if (dt <= 0) dt = 1
                busy = 100 * (total - idle) / total
                printf "%s,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f,%d,%s,%.0f,%.0f,%.1f,%d,%.0f\n",
                    stamp, now - t0, busy,
                    100 * ((c[1] - q[1]) + (c[2] - q[2])) / total, 100 * ((c[3] - q[3]) + (c[6] - q[6]) + (c[7] - q[7])) / total,
                    100 * (c[5] - q[5]) / total, busy * cores / 100, cores, loadavg,
                    (m[1] - m[2]) / 1024, m[2] / 1024,
                    100 * (x[1] - y[1]) / ticks / dt, x[2], x[3] * page / 1048576
            }'
        fi
        prev_node=$node; prev_proc=$proc; prev_t=$now
        sleep 2
    done
}

status=0
"$@" &
app=$!
cpu_monitor "$app" > "${monitor}_${host}_cpu.csv" 2>&1 &
monitors+=($!)
wait "$app" || status=$?
kill "${monitors[@]}" 2> /dev/null || true
wait 2> /dev/null || true
exit "$status"
