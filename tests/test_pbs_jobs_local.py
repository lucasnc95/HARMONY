#!/usr/bin/env python3
"""Offline local-runner tests for relocated PBS scripts and adaptive_n1..n3."""

import os
import shutil
import subprocess
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_PBS_DIR = os.path.join(ROOT_DIR, "scripts", "pbs")
QSUB_LOCAL = os.path.join(SCRIPTS_PBS_DIR, "qsub_local.sh")


class TestRelocatedPbsLayout(unittest.TestCase):
    def test_no_pbs_files_at_repo_root(self):
        root_pbs = sorted(
            name for name in os.listdir(ROOT_DIR) if name.endswith(".pbs")
        )
        self.assertEqual(root_pbs, [], f"Unexpected .pbs files at repo root: {root_pbs}")

    def test_relocated_pbs_files_exist_under_scripts_pbs(self):
        for name in (
            "job_harmony_super.pbs",
            "job_harmony_balance_modes.pbs",
            "job_harmony_erad_hwtopolb.pbs",
        ):
            self.assertTrue(
                os.path.isfile(os.path.join(SCRIPTS_PBS_DIR, name)),
                f"Expected scripts/pbs/{name}",
            )

    def test_relocated_wrapper_comments_reference_scripts_pbs(self):
        for name in ("job_harmony_balance_modes.pbs", "job_harmony_erad_hwtopolb.pbs"):
            path = os.path.join(SCRIPTS_PBS_DIR, name)
            with open(path, encoding="utf-8") as fh:
                content = fh.read()
            self.assertIn(f"qsub scripts/pbs/{name}", content)


class TestAdaptivePbsLocalRunner(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(prefix="test_adaptive_pbs_")
        self.work_dir = self.tmpdir.name
        self.mock_bin_dir = os.path.join(self.work_dir, "mock_bin")
        self.bin_dir = os.path.join(self.work_dir, "bin")
        self.scripts_pbs_dir = os.path.join(self.work_dir, "scripts", "pbs")
        os.makedirs(self.mock_bin_dir, exist_ok=True)
        os.makedirs(self.bin_dir, exist_ok=True)
        os.makedirs(self.scripts_pbs_dir, exist_ok=True)

        for name in (
            "qsub_local.sh",
            "job_env.sh",
            "rank_wrapper.sh",
            "adaptive_n1.pbs",
            "adaptive_n2.pbs",
            "adaptive_n3.pbs",
        ):
            dst = os.path.join(self.scripts_pbs_dir, name)
            shutil.copy2(os.path.join(SCRIPTS_PBS_DIR, name), dst)
            if name == "qsub_local.sh":
                os.chmod(dst, 0o755)

        self.module_log = os.path.join(self.work_dir, "module.log")
        self._write_exec(
            os.path.join(self.mock_bin_dir, "module"),
            f'#!/bin/sh\necho "$*" >> "{self.module_log}"\nexit 0\n',
        )

        self.mpirun_log = os.path.join(self.work_dir, "mpirun.log")
        self._write_exec(
            os.path.join(self.mock_bin_dir, "mpirun"),
            f"""#!/usr/bin/env bash
np="unknown"
args=("$@")
i=0
while [[ $i -lt ${{#args[@]}} ]]; do
    case "${{args[$i]}}" in
        -np|-n)
            np="${{args[$((i+1))]}}"
            i=$((i+2))
            ;;
        --allow-run-as-root|--oversubscribe)
            i=$((i+1))
            ;;
        *)
            break
            ;;
    esac
done
echo "mpirun np=$np nodefile_lines=$(wc -l < "$PBS_NODEFILE") $*" >> "{self.mpirun_log}"
cmd=("${{args[@]:$i}}")
if [[ "${{cmd[0]:-}}" == "bash" && "${{cmd[1]:-}}" == *"rank_wrapper.sh" ]]; then
    # Skip wrapper in stubbed environment and execute target directly
    idx=2
    while [[ $idx -lt ${{#cmd[@]}} && "${{cmd[$idx]}}" != "--" ]]; do idx=$((idx+1)); done
    cmd=("${{cmd[@]:$((idx+1))}}")
fi
"${{cmd[@]}}"
""",
        )

        # Create dummy workload binaries expected by adaptive_n*.pbs
        self._write_exec(
            os.path.join(self.bin_dir, "migration_profiler"),
            '#!/usr/bin/env bash\necho "0 1 1.0" > "$1"\n',
        )
        for rel in (
            ("examples", "his", "bin", "his"),
            ("examples", "stencil2d", "bin", "stencil2d"),
            ("examples", "cardiac_tissue", "bin", "cardiac_tissue"),
        ):
            target = os.path.join(self.work_dir, *rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            self._write_exec(
                target,
                """#!/usr/bin/env bash
timing=""
report_csv=""
report_json=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --timing-file) timing="$2"; shift 2 ;;
        --report-csv) report_csv="$2"; shift 2 ;;
        --execution-report) report_json="$2"; shift 2 ;;
        *) shift ;;
    esac
done
[[ -n "$timing" ]] && echo "0.01" >> "$timing"
[[ -n "$report_csv" ]] && echo "#run,wall_s" > "$report_csv"
[[ -n "$report_json" ]] && echo '{}' > "$report_json"
exit 0
""",
            )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_exec(self, path, content):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(path, 0o755)

    def test_adaptive_scripts_source_job_env_and_use_run_mpi(self):
        for name in ("adaptive_n1.pbs", "adaptive_n2.pbs", "adaptive_n3.pbs"):
            with open(os.path.join(SCRIPTS_PBS_DIR, name), encoding="utf-8") as fh:
                content = fh.read()
            self.assertIn('MODULES="${MODULES-gnu13 openmpi5}"', content)
            self.assertIn("scripts/pbs/job_env.sh", content)
            self.assertIn("run_mpi ", content)
            self.assertNotIn("module load gnu13 openmpi5 ||", content)
            self.assertNotRegex(content, r"(?m)^\s*(?:if\s+)?prun\s+")
        with open(os.path.join(SCRIPTS_PBS_DIR, "adaptive_n3.pbs"), encoding="utf-8") as fh:
            n3_content = fh.read()
        self.assertIn("export ONE_RANK_PER_NODE=${ONE_RANK_PER_NODE:-1}", n3_content)
        self.assertNotIn("awk '!seen[$0]++'", n3_content)
        self.assertLess(
            n3_content.index("ONE_RANK_PER_NODE"),
            n3_content.index("scripts/pbs/job_env.sh"),
        )

    def test_adaptive_scripts_run_via_qsub_local_preserving_np(self):
        for name, expected_np in (
            ("adaptive_n1.pbs", 1),
            ("adaptive_n2.pbs", 2),
            ("adaptive_n3.pbs", 3),
        ):
            with self.subTest(script=name, expected_np=expected_np):
                if os.path.exists(self.mpirun_log):
                    os.remove(self.mpirun_log)
                if os.path.exists(self.module_log):
                    os.remove(self.module_log)
                out_dir = os.path.join(self.work_dir, f"out_{name}")
                env = os.environ.copy()
                env["PATH"] = self.mock_bin_dir + os.pathsep + env.get("PATH", "")
                env["HARMONY_ROOT"] = self.work_dir
                env.pop("LAUNCHER", None)
                env.pop("MODULES", None)
                env.pop("ONE_RANK_PER_NODE", None)
                proc = subprocess.run(
                    [
                        "bash",
                        os.path.join(self.scripts_pbs_dir, "qsub_local.sh"),
                        "-v",
                        f"OUT_DIR={out_dir},BENCHES=his,RUNS=1,CHECK=1,MONITOR=0",
                        os.path.join(self.scripts_pbs_dir, name),
                    ],
                    cwd=self.work_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
                self.assertIn(f"MPI processes:   {expected_np}", proc.stdout)
                with open(self.mpirun_log, encoding="utf-8") as fh:
                    calls = fh.read().strip().splitlines()
                self.assertTrue(calls, f"Expected mpirun invocations for {name}")
                for line in calls:
                    self.assertIn(f"np={expected_np}", line)
                    self.assertIn(f"nodefile_lines={expected_np}", line)
                if os.path.exists(self.module_log):
                    with open(self.module_log, encoding="utf-8") as fh:
                        self.assertNotIn("load ", fh.read())


class TestBenchmarkJobsLocalRunner(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(prefix="test_bench_pbs_local_")
        self.work_dir = self.tmpdir.name
        self.bin_dir = os.path.join(self.work_dir, "bin")
        self.test_bin_dir = os.path.join(self.work_dir, "tests", "bin")
        self.examples_dir = os.path.join(self.work_dir, "examples")
        self.mock_bin_dir = os.path.join(self.work_dir, "mock_bin")
        self.scripts_pbs_dir = os.path.join(self.work_dir, "scripts", "pbs")
        self.benchmarks_dir = os.path.join(self.work_dir, "benchmarks")
        for path in (
            self.bin_dir,
            self.test_bin_dir,
            self.mock_bin_dir,
            self.scripts_pbs_dir,
            self.benchmarks_dir,
            os.path.join(self.examples_dir, "his", "bin"),
            os.path.join(self.examples_dir, "stencil2d", "bin"),
            os.path.join(self.examples_dir, "cardiac_tissue", "bin"),
        ):
            os.makedirs(path, exist_ok=True)

        for name in (
            "qsub_local.sh",
            "job_env.sh",
            "rank_wrapper.sh",
            "run_benchmark_job.sh",
            "job_harmony_balance_modes.pbs",
            "job_harmony_erad_hwtopolb.pbs",
        ):
            dst = os.path.join(self.scripts_pbs_dir, name)
            shutil.copy2(os.path.join(SCRIPTS_PBS_DIR, name), dst)
            if name in ("qsub_local.sh", "run_benchmark_job.sh"):
                os.chmod(dst, 0o755)
        for name in ("run_super_matrix.sh", "analyze_super_matrix.py", "telemetry_probe.sh"):
            dst = os.path.join(self.benchmarks_dir, name)
            shutil.copy2(os.path.join(ROOT_DIR, "benchmarks", name), dst)
            if name.endswith(".sh"):
                os.chmod(dst, 0o755)

        self.module_log = os.path.join(self.work_dir, "module.log")
        self._write_exec(
            os.path.join(self.mock_bin_dir, "module"),
            f'#!/bin/sh\necho "$*" >> "{self.module_log}"\nexit 0\n',
        )

        self.call_log = os.path.join(self.work_dir, "mpirun.log")
        self._write_exec(
            os.path.join(self.mock_bin_dir, "mpirun"),
            f"""#!/usr/bin/env bash
echo "mpirun $*" >> "{self.call_log}"
args=("$@")
i=0
while [[ $i -lt ${{#args[@]}} ]]; do
    case "${{args[$i]}}" in
        -np|-n) i=$((i+2)) ;;
        --allow-run-as-root|--oversubscribe) i=$((i+1)) ;;
        *) break ;;
    esac
done
cmd=("${{args[@]:$i}}")
if [[ "${{cmd[0]:-}}" == "bash" && "${{cmd[1]:-}}" == *"rank_wrapper.sh" ]]; then
    idx=2
    while [[ $idx -lt ${{#cmd[@]}} && "${{cmd[$idx]}}" != "--" ]]; do idx=$((idx+1)); done
    cmd=("${{cmd[@]:$((idx+1))}}")
fi
"${{cmd[@]}}"
""",
        )

        self._write_exec(
            os.path.join(self.bin_dir, "topo_probe"),
            """#!/usr/bin/env bash
out=""
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--output-json" ]]; then out="$2"; shift 2; else shift; fi
done
printf '{"synthetic":false,"pcie_latency_ns":[1,2],"mpi_latency_ns":[1,2,3,4]}\\n' > "$out"
echo "rank_device_counts=1,1"
""",
        )
        self._write_exec(
            os.path.join(self.test_bin_dir, "test_async_halo_opencl"),
            "#!/usr/bin/env bash\nexit 0\n",
        )
        for rel in (
            ("bin", "kneighbor"),
            ("bin", "leanmd"),
            ("examples", "his", "bin", "his"),
            ("examples", "stencil2d", "bin", "stencil2d"),
            ("examples", "cardiac_tissue", "bin", "cardiac_tissue"),
        ):
            self._write_exec(
                os.path.join(self.work_dir, *rel),
                """#!/usr/bin/env bash
report=""
exec_report=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --report-csv) report="$2"; shift 2 ;;
        --execution-report) exec_report="$2"; shift 2 ;;
        *) shift ;;
    esac
done
if [[ -n "$report" ]]; then
    printf '#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,balance_attempts,balance_attempts_applied,bytes_moved\\nrun,0.01,5,2,2,0,0,0,0,0\\n' > "$report"
fi
if [[ -n "$exec_report" ]]; then
    printf '{"summary":{"wall_s":0.01}}\\n' > "$exec_report"
fi
exit 0
""",
            )

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_exec(self, path, content):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(path, 0o755)

    def test_balance_modes_and_erad_hwtopolb_via_qsub_local_rewrite_np_and_out_dir(self):
        for script_name, extra_v in (
            (
                "job_harmony_balance_modes.pbs",
                "BENCH_BENCHMARKS=his,BENCH_POLICIES=adaptive",
            ),
            (
                "job_harmony_erad_hwtopolb.pbs",
                "BENCH_BENCHMARKS=kneighbor,BENCH_ALGOS=erad",
            ),
        ):
            with self.subTest(script=script_name):
                if os.path.exists(self.call_log):
                    os.remove(self.call_log)
                if os.path.exists(self.module_log):
                    os.remove(self.module_log)
                custom_out = os.path.join(self.work_dir, f"out_{script_name}")
                env = os.environ.copy()
                env["PATH"] = self.mock_bin_dir + os.pathsep + env.get("PATH", "")
                env["HARMONY_ROOT"] = self.work_dir
                env.pop("LAUNCHER", None)
                env.pop("MODULES", None)
                proc = subprocess.run(
                    [
                        "bash",
                        os.path.join(self.scripts_pbs_dir, "qsub_local.sh"),
                        "-v",
                        f"OUT_DIR={custom_out},BENCH_SCALES=small,BENCH_REPETITIONS=1,BENCH_ITERATIONS=5,BENCH_SEEDS=42,BENCH_NPS=2 4 8,{extra_v}",
                        os.path.join(self.scripts_pbs_dir, script_name),
                    ],
                    cwd=self.work_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
                self.assertTrue(os.path.isfile(os.path.join(custom_out, "np-2", "small", "run_manifest.json")))
                self.assertTrue(os.path.isfile(os.path.join(custom_out, "np-4", "small", "run_manifest.json")))
                self.assertTrue(os.path.isfile(os.path.join(custom_out, "np-8", "small", "run_manifest.json")))
                with open(self.call_log, encoding="utf-8") as fh:
                    calls = fh.read()
                self.assertIn("-np 2", calls)
                self.assertIn("-np 4", calls)
                self.assertIn("-np 8", calls)
                self.assertIn("--oversubscribe", calls)
                if os.path.exists(self.module_log):
                    with open(self.module_log, encoding="utf-8") as fh:
                        self.assertNotIn("load ", fh.read())

    def test_non_local_malformed_8_slot_nodefile_still_rejected(self):
        bad_nodefile = os.path.join(self.work_dir, "bad_nodefile")
        with open(bad_nodefile, "w", encoding="utf-8") as fh:
            fh.write("compute-9-9\n" * 8)
        env = os.environ.copy()
        env["PATH"] = self.mock_bin_dir + os.pathsep + env.get("PATH", "")
        env["PBS_O_WORKDIR"] = self.work_dir
        env["PBS_NODEFILE"] = bad_nodefile
        env["PBS_JOBID"] = "bad.1"
        env["HARMONY_ROOT"] = self.work_dir
        env["MODULES"] = ""
        env["LAUNCHER"] = "mpirun -np 8"
        env["BENCH_BENCHMARKS"] = "his"
        proc = subprocess.run(
            ["bash", os.path.join(self.scripts_pbs_dir, "run_benchmark_job.sh"), "balance_modes"],
            cwd=self.work_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("3+3+2", proc.stderr)


if __name__ == "__main__":
    unittest.main()
