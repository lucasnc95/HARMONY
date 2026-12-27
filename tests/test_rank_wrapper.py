#!/usr/bin/env python3
"""Offline unit tests for scripts/pbs/rank_wrapper.sh local-rank monitor gating (#61)."""

import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RANK_WRAPPER = REPO_ROOT / "scripts" / "pbs" / "rank_wrapper.sh"

LOCAL_RANK_VARS = (
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "PMIX_LOCAL_RANK",
    "PMI_LOCAL_RANK",
    "MPI_LOCALRANKID",
    "MV2_COMM_WORLD_LOCAL_RANK",
)

CPU_CSV_HEADER = (
    "timestamp,elapsed_s,node_cpu_pct,user_pct,system_pct,iowait_pct,"
    "busy_cores,cores,load1,mem_used_mib,mem_available_mib,"
    "process_cpu_pct,process_threads,process_rss_mib"
)

GPU_CSV_HEADER = (
    "timestamp, index, name, clocks.sm [MHz], clocks.max.sm [MHz], "
    "clocks.mem [MHz], temperature.gpu, power.draw [W], power.limit [W], "
    "utilization.gpu [%], memory.used [MiB], clocks_event_reasons.active"
)

MOCK_NVIDIA_SMI_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail

log_file="${MOCK_NVIDIA_SMI_LOG:-}"
pid_file="${MOCK_NVIDIA_SMI_MONITOR_PID:-}"
rank_tag="${OMPI_COMM_WORLD_LOCAL_RANK:-${PMIX_LOCAL_RANK:-${PMI_LOCAL_RANK:-${MPI_LOCALRANKID:-${MV2_COMM_WORLD_LOCAL_RANK:-unset}}}}}"

if [ -n "$log_file" ]; then
    printf '%s|%s|%s\\n' "$$" "$rank_tag" "$*" >> "$log_file"
fi

if [ "${1:-}" = "-L" ]; then
    if [ "${MOCK_NVIDIA_SMI_MIG:-0}" = "1" ]; then
        echo "GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-00000000)"
        echo "  MIG 1g.10gb Device 0: (UUID: MIG-00000000)"
    else
        echo "GPU 0: NVIDIA A100-SXM4-80GB (UUID: GPU-00000000)"
    fi
    exit 0
fi

if [[ "$*" == *"--query-compute-apps="* ]]; then
    echo "GPU-00000000, 1234, app, 512 MiB"
    exit 0
fi

if [[ "$*" == *"--format=csv,noheader"* ]]; then
    if [[ "$*" == *"clocks_event_reasons.active"* ]]; then
        echo "2026/12/26 00:00:00.000, 0, NVIDIA A100, 1410 MHz, 1410 MHz, 1215 MHz, 40, 60.0 W, 400.0 W, 50 %, 512 MiB, 0x0000000000000000"
        exit 0
    fi
    exit 1
fi

if [[ "$*" == *"-l 2"* ]]; then
    if [ -n "$pid_file" ]; then
        printf '%s\\n' "$$" >> "$pid_file"
    fi
    trap 'exit 0' TERM INT
    echo "timestamp, index, name, clocks.sm [MHz], clocks.max.sm [MHz], clocks.mem [MHz], temperature.gpu, power.draw [W], power.limit [W], utilization.gpu [%], memory.used [MiB], clocks_event_reasons.active"
    while true; do
        echo "2026/12/26 00:00:00.000, 0, NVIDIA A100, 1410 MHz, 1410 MHz, 1215 MHz, 40, 60.0 W, 400.0 W, 50 %, 512 MiB, 0x0000000000000000"
        sleep 2 &
        wait $! || true
    done
fi

exit 0
"""


def _short_hostname() -> str:
    return socket.gethostname().split(".", 1)[0]


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Treat zombie processes as exited.
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        content = stat_path.read_text(encoding="utf-8", errors="ignore")
        parts = content.rsplit(")", 1)
        if len(parts) == 2 and parts[1].strip().startswith("Z"):
            return False
    return True


def _wait_for_pids_exit(pids, timeout_s: float = 5.0) -> list[int]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        alive = [pid for pid in pids if _pid_is_alive(pid)]
        if not alive:
            return []
        time.sleep(0.05)
    return [pid for pid in pids if _pid_is_alive(pid)]


class RankWrapperTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_rank_wrapper_"))
        self.bin_dir = self.tmpdir / "bin"
        self.bin_dir.mkdir()
        self.mock_smi = self.bin_dir / "nvidia-smi"
        self.mock_smi.write_text(MOCK_NVIDIA_SMI_SCRIPT, encoding="utf-8")
        self.mock_smi.chmod(self.mock_smi.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.host = _short_hostname()
        self.smi_log = self.tmpdir / "nvidia_smi.log"
        self.smi_pid_file = self.tmpdir / "nvidia_smi_monitor.pids"
        self.monitor_prefix = str(self.tmpdir / "mon")

    def tearDown(self) -> None:
        if self.smi_pid_file.exists():
            for line in self.smi_pid_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.isdigit():
                    try:
                        os.kill(int(line), 9)
                    except OSError:
                        pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _base_env(self, local_rank_env: dict[str, str] | None = None, mig: bool = False) -> dict[str, str]:
        env = os.environ.copy()
        for key in LOCAL_RANK_VARS:
            env.pop(key, None)
        env["PATH"] = f"{self.bin_dir}:{env.get('PATH', '')}"
        env["MOCK_NVIDIA_SMI_LOG"] = str(self.smi_log)
        env["MOCK_NVIDIA_SMI_MONITOR_PID"] = str(self.smi_pid_file)
        env["MOCK_NVIDIA_SMI_MIG"] = "1" if mig else "0"
        if local_rank_env:
            env.update(local_rank_env)
        return env

    def _monitor_paths(self, prefix: str | None = None) -> tuple[Path, Path, Path]:
        base = prefix or self.monitor_prefix
        return (
            Path(f"{base}_{self.host}_cpu.csv"),
            Path(f"{base}_{self.host}_gpu.csv"),
            Path(f"{base}_{self.host}_procs.txt"),
        )

    def _read_smi_log(self) -> list[tuple[str, str, str]]:
        if not self.smi_log.exists():
            return []
        entries = []
        for line in self.smi_log.read_text(encoding="utf-8").splitlines():
            parts = line.split("|", 2)
            if len(parts) == 3:
                entries.append((parts[0], parts[1], parts[2]))
        return entries

    def _read_monitor_pids(self) -> list[int]:
        if not self.smi_pid_file.exists():
            return []
        return [
            int(line.strip())
            for line in self.smi_pid_file.read_text(encoding="utf-8").splitlines()
            if line.strip().isdigit()
        ]

    def _wait_for_cpu_row_cmd(self, cpu_csv: Path, timeout_s: float = 8.0) -> list[str]:
        code = (
            "import pathlib, time\n"
            f"p = pathlib.Path({str(cpu_csv)!r})\n"
            f"deadline = time.monotonic() + {timeout_s}\n"
            "while time.monotonic() < deadline:\n"
            "    if p.exists() and len([l for l in p.read_text().splitlines() if l.strip()]) >= 2:\n"
            "        break\n"
            "    time.sleep(0.1)\n"
        )
        return [sys.executable, "-c", code]

    def test_ompi_concurrent_ranks_only_local_rank_0_writes_monitors(self) -> None:
        cpu_csv, gpu_csv, procs_txt = self._monitor_paths()
        procs: dict[str, subprocess.Popen[str]] = {}
        marker_files = {r: self.tmpdir / f"rank_{r}.done" for r in ("0", "1", "2")}

        for rank in ("0", "1", "2"):
            if rank == "0":
                inner = (
                    "import pathlib, time\n"
                    f"cpu = pathlib.Path({str(cpu_csv)!r})\n"
                    f"procs = pathlib.Path({str(procs_txt)!r})\n"
                    f"gpu = pathlib.Path({str(gpu_csv)!r})\n"
                    "deadline = time.monotonic() + 8.0\n"
                    "while time.monotonic() < deadline:\n"
                    "    if cpu.exists() and len([l for l in cpu.read_text().splitlines() if l.strip()]) >= 2 "
                    "and procs.exists() and procs.read_text().strip() "
                    "and gpu.exists() and gpu.read_text().strip():\n"
                    "        break\n"
                    "    time.sleep(0.1)\n"
                    f"pathlib.Path({str(marker_files[rank])!r}).write_text('ok')\n"
                )
            else:
                inner = (
                    "import pathlib, time; "
                    "time.sleep(0.6); "
                    f"pathlib.Path({str(marker_files[rank])!r}).write_text('ok')\n"
                )
            cmd = [
                "bash",
                str(RANK_WRAPPER),
                f"--monitor={self.monitor_prefix}",
                "--",
                sys.executable,
                "-c",
                inner,
            ]
            procs[rank] = subprocess.Popen(
                cmd,
                env=self._base_env({"OMPI_COMM_WORLD_LOCAL_RANK": rank}),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

        for rank, proc in procs.items():
            stdout, stderr = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, msg=f"rank {rank} failed: stdout={stdout!r} stderr={stderr!r}")
            self.assertTrue(marker_files[rank].exists(), msg=f"rank {rank} did not run wrapped command")

        self.assertTrue(cpu_csv.exists())
        self.assertTrue(gpu_csv.exists())
        self.assertTrue(procs_txt.exists())

        cpu_lines = [line for line in cpu_csv.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(cpu_lines), 2, msg=f"expected header + >=1 row, got: {cpu_lines!r}")
        self.assertEqual(cpu_lines[0], CPU_CSV_HEADER)
        self.assertEqual(cpu_lines.count(CPU_CSV_HEADER), 1, msg=f"duplicate headers in cpu.csv: {cpu_lines!r}")
        for row in cpu_lines[1:]:
            self.assertEqual(len(row.split(",")), 14, msg=f"malformed cpu.csv row: {row!r}")

        gpu_lines = [line for line in gpu_csv.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(gpu_lines), 2)
        self.assertEqual(gpu_lines[0], GPU_CSV_HEADER)
        self.assertEqual(gpu_lines.count(GPU_CSV_HEADER), 1, msg=f"duplicate headers in gpu.csv: {gpu_lines!r}")

        procs_text = procs_txt.read_text(encoding="utf-8")
        self.assertIn("=== ", procs_text)
        self.assertEqual(procs_text.count("=== "), 1, msg=f"unexpected duplicate procs snapshots: {procs_text!r}")

        entries = self._read_smi_log()
        self.assertTrue(entries, "expected rank 0 to invoke nvidia-smi")
        ranks_seen = {rank_tag for _, rank_tag, _ in entries}
        self.assertEqual(ranks_seen, {"0"}, msg=f"unexpected ranks invoked nvidia-smi: {entries!r}")
        monitor_calls = [e for e in entries if "-l 2" in e[2]]
        self.assertEqual(len(monitor_calls), 1, msg=f"expected exactly 1 GPU monitor launch, got: {monitor_calls!r}")

        alive = _wait_for_pids_exit(self._read_monitor_pids())
        self.assertEqual(alive, [], msg=f"background nvidia-smi monitor still alive: {alive}")

    def test_other_mpi_local_rank_env_vars_gate_monitoring(self) -> None:
        for var in ("PMI_LOCAL_RANK", "PMIX_LOCAL_RANK", "MPI_LOCALRANKID", "MV2_COMM_WORLD_LOCAL_RANK"):
            with self.subTest(env_var=var):
                prefix_nz = str(self.tmpdir / f"mon_{var}_1")
                cpu_nz, gpu_nz, procs_nz = self._monitor_paths(prefix_nz)
                self.smi_log.unlink(missing_ok=True)
                self.smi_pid_file.unlink(missing_ok=True)

                res_nz = subprocess.run(
                    ["bash", str(RANK_WRAPPER), f"--monitor={prefix_nz}", "--", "true"],
                    env=self._base_env({var: "1"}),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res_nz.returncode, 0, msg=res_nz.stderr)
                self.assertFalse(cpu_nz.exists(), f"{var}=1 must not create cpu.csv")
                self.assertFalse(gpu_nz.exists(), f"{var}=1 must not create gpu.csv")
                self.assertFalse(procs_nz.exists(), f"{var}=1 must not create procs.txt")
                self.assertEqual(self._read_smi_log(), [], f"{var}=1 must not invoke nvidia-smi")

                prefix_z = str(self.tmpdir / f"mon_{var}_0")
                cpu_z, gpu_z, procs_z = self._monitor_paths(prefix_z)
                res_z = subprocess.run(
                    ["bash", str(RANK_WRAPPER), f"--monitor={prefix_z}", "--", *self._wait_for_cpu_row_cmd(cpu_z)],
                    env=self._base_env({var: "0"}),
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(res_z.returncode, 0, msg=res_z.stderr)
                self.assertTrue(cpu_z.exists(), f"{var}=0 must create cpu.csv")
                self.assertTrue(gpu_z.exists(), f"{var}=0 must create gpu.csv")
                self.assertTrue(procs_z.exists(), f"{var}=0 must create procs.txt")
                monitor_calls = [e for e in self._read_smi_log() if "-l 2" in e[2]]
                self.assertEqual(len(monitor_calls), 1, msg=f"{var}=0 must launch one GPU monitor")
                self.assertEqual(_wait_for_pids_exit(self._read_monitor_pids()), [])

    def test_unset_local_rank_defaults_to_rank_0(self) -> None:
        cpu_csv, gpu_csv, procs_txt = self._monitor_paths()
        res = subprocess.run(
            ["bash", str(RANK_WRAPPER), f"--monitor={self.monitor_prefix}", "--", *self._wait_for_cpu_row_cmd(cpu_csv)],
            env=self._base_env(None),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertTrue(cpu_csv.exists())
        self.assertTrue(gpu_csv.exists())
        self.assertTrue(procs_txt.exists())
        cpu_lines = [line for line in cpu_csv.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(cpu_lines[0], CPU_CSV_HEADER)
        self.assertGreaterEqual(len(cpu_lines), 2)
        monitor_calls = [e for e in self._read_smi_log() if "-l 2" in e[2]]
        self.assertEqual(len(monitor_calls), 1)
        self.assertEqual(_wait_for_pids_exit(self._read_monitor_pids()), [])

    def test_nonzero_local_rank_still_runs_check_gpus_and_rejects_mig(self) -> None:
        cpu_csv, gpu_csv, procs_txt = self._monitor_paths()
        marker = self.tmpdir / "should_not_exist"
        res = subprocess.run(
            [
                "bash",
                str(RANK_WRAPPER),
                "--check-gpus",
                f"--monitor={self.monitor_prefix}",
                "--",
                "touch",
                str(marker),
            ],
            env=self._base_env({"OMPI_COMM_WORLD_LOCAL_RANK": "1"}, mig=True),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 3, msg=f"stdout={res.stdout!r} stderr={res.stderr!r}")
        self.assertIn("ERROR: a MIG instance is visible", res.stderr)
        self.assertFalse(marker.exists(), "wrapped command must not run after MIG failure")
        self.assertFalse(cpu_csv.exists())
        self.assertFalse(gpu_csv.exists())
        self.assertFalse(procs_txt.exists())

    def test_nonzero_local_rank_check_gpus_without_mig_skips_monitors(self) -> None:
        cpu_csv, gpu_csv, procs_txt = self._monitor_paths()
        res = subprocess.run(
            [
                "bash",
                str(RANK_WRAPPER),
                "--check-gpus",
                f"--monitor={self.monitor_prefix}",
                "--",
                "echo",
                "rank-ok",
            ],
            env=self._base_env({"OMPI_COMM_WORLD_LOCAL_RANK": "2"}, mig=False),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "rank-ok")
        self.assertIn("GPU 0: NVIDIA A100-SXM4-80GB", res.stderr)
        self.assertFalse(cpu_csv.exists())
        self.assertFalse(gpu_csv.exists())
        self.assertFalse(procs_txt.exists())
        entries = self._read_smi_log()
        self.assertEqual([args for _, _, args in entries], ["-L"])

    def test_exit_code_propagation_and_monitor_cleanup(self) -> None:
        for rank, code in (("1", 0), ("1", 17), ("0", 0), ("0", 17)):
            with self.subTest(local_rank=rank, exit_code=code):
                prefix = str(self.tmpdir / f"mon_r{rank}_e{code}")
                cpu_csv, gpu_csv, procs_txt = self._monitor_paths(prefix)
                self.smi_log.unlink(missing_ok=True)
                self.smi_pid_file.unlink(missing_ok=True)

                res = subprocess.run(
                    [
                        "bash",
                        str(RANK_WRAPPER),
                        f"--monitor={prefix}",
                        "--",
                        "bash",
                        "-c",
                        f"exit {code}",
                    ],
                    env=self._base_env({"OMPI_COMM_WORLD_LOCAL_RANK": rank}),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, code, msg=f"rank={rank} stderr={res.stderr!r}")
                if rank == "0":
                    self.assertTrue(cpu_csv.exists())
                    self.assertTrue(gpu_csv.exists())
                    self.assertTrue(procs_txt.exists())
                    self.assertEqual(_wait_for_pids_exit(self._read_monitor_pids()), [])
                else:
                    self.assertFalse(cpu_csv.exists())
                    self.assertFalse(gpu_csv.exists())
                    self.assertFalse(procs_txt.exists())
                    self.assertEqual(self._read_smi_log(), [])

    def test_local_rank_env_precedence_and_empty_fallback(self) -> None:
        prefix = str(self.tmpdir / "mon_prec")
        cpu_csv, gpu_csv, procs_txt = self._monitor_paths(prefix)
        res = subprocess.run(
            ["bash", str(RANK_WRAPPER), f"--monitor={prefix}", "--", "true"],
            env=self._base_env({"OMPI_COMM_WORLD_LOCAL_RANK": "1", "PMI_LOCAL_RANK": "0"}),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertFalse(cpu_csv.exists())
        self.assertFalse(gpu_csv.exists())
        self.assertFalse(procs_txt.exists())

        res_empty = subprocess.run(
            ["bash", str(RANK_WRAPPER), f"--monitor={prefix}", "--", "true"],
            env=self._base_env({"OMPI_COMM_WORLD_LOCAL_RANK": "", "PMI_LOCAL_RANK": "1"}),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res_empty.returncode, 0, msg=res_empty.stderr)
        self.assertFalse(cpu_csv.exists())
        self.assertFalse(gpu_csv.exists())
        self.assertFalse(procs_txt.exists())


if __name__ == "__main__":
    unittest.main()
