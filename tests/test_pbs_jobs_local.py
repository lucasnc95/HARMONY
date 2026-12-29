#!/usr/bin/env python3
"""Offline local-runner tests for relocated PBS scripts and unified adaptive paper dispatch."""

import os
import shlex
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


    def test_duplicate_adaptive_pbs_scripts_removed(self):
        for name in ("adaptive_n1.pbs", "adaptive_n2.pbs", "adaptive_n3.pbs"):
            self.assertFalse(
                os.path.exists(os.path.join(SCRIPTS_PBS_DIR, name)),
                f"Duplicate scripts/pbs/{name} should be retired in favor of paper_n*.pbs + CONFIGS=adaptive",
            )


class TestPaperAdaptiveLocalRunner(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(prefix="test_paper_adaptive_pbs_")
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
            "paper_cases.sh",
            "paper_run.sh",
            "paper_stats.sh",
            "paper_n1.pbs",
            "paper_n2.pbs",
            "paper_n3.pbs",
        ):
            dst = os.path.join(self.scripts_pbs_dir, name)
            shutil.copy2(os.path.join(SCRIPTS_PBS_DIR, name), dst)
            if name in ("qsub_local.sh", "paper_stats.sh"):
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

        # Create dummy workload binaries expected by paper_run.sh
        self.profiler_log = os.path.join(self.work_dir, "profiler.log")
        self._write_exec(
            os.path.join(self.bin_dir, "migration_profiler"),
            f'#!/usr/bin/env bash\necho "$1" >> "{self.profiler_log}"\necho "0 1 1.0" > "$1"\n',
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
if [[ "${FAIL_CHECK_BENCH:-0}" = "1" ]]; then
    echo "error: synthetic check failure" >&2
    exit 9
fi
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

    def _base_env(self):
        env = os.environ.copy()
        env["PATH"] = self.mock_bin_dir + os.pathsep + env.get("PATH", "")
        env["HARMONY_ROOT"] = self.work_dir
        env.pop("LAUNCHER", None)
        env.pop("MODULES", None)
        env.pop("ONE_RANK_PER_NODE", None)
        return env

    def test_paper_scripts_run_adaptive_via_qsub_local_preserving_np_and_check(self):
        for name, scenario, expected_np in (
            ("paper_n1.pbs", "n1", 1),
            ("paper_n2.pbs", "n2", 2),
            ("paper_n3.pbs", "n3", 3),
        ):
            with self.subTest(script=name, expected_np=expected_np):
                for log_file in (self.mpirun_log, self.module_log, self.profiler_log):
                    if os.path.exists(log_file):
                        os.remove(log_file)
                out_dir = os.path.join(self.work_dir, f"out_{name}")
                proc = subprocess.run(
                    [
                        "bash",
                        os.path.join(self.scripts_pbs_dir, "qsub_local.sh"),
                        "-v",
                        f"OUT_DIR={out_dir},BENCHES=his:cardiac,CONFIGS=adaptive,RUNS=1,CHECK=1,MONITOR=0",
                        os.path.join(self.scripts_pbs_dir, name),
                    ],
                    cwd=self.work_dir,
                    env=self._base_env(),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
                self.assertIn(f"Allocation: {expected_np} MPI ranks", proc.stdout)
                with open(self.mpirun_log, encoding="utf-8") as fh:
                    calls = fh.read().strip().splitlines()
                self.assertTrue(calls, f"Expected mpirun invocations for {name}")
                for line in calls:
                    self.assertIn(f"np={expected_np}", line)
                    self.assertIn(f"nodefile_lines={expected_np}", line)
                # Adaptive mode passes --balance-mode adaptive --balance-warmup 10 without --rebalance-interval
                his_calls = [c for c in calls if "/examples/his/bin/his " in c]
                self.assertEqual(len(his_calls), 2, f"Expected check + 1 measured run, got {his_calls}")
                for call in his_calls:
                    self.assertIn("--balance-mode adaptive --balance-warmup 10", call)
                    self.assertNotIn("--rebalance-interval", call)
                self.assertIn("--iterations 20", his_calls[0])
                # Cardiac CHECK=1 converts 20 iterations to --time 1 (not --time 20)
                cardiac_calls = [c for c in calls if "/examples/cardiac_tissue/bin/cardiac_tissue " in c]
                self.assertEqual(len(cardiac_calls), 2)
                self.assertIn("--time 1 ", cardiac_calls[0])
                self.assertTrue(
                    os.path.isfile(os.path.join(out_dir, "his", "double", scenario, "adaptive", "check.log"))
                )
                if os.path.exists(self.module_log):
                    with open(self.module_log, encoding="utf-8") as fh:
                        self.assertNotIn("load ", fh.read())

    def test_paper_check_failure_aborts_before_measured_runs(self):
        out_dir = os.path.join(self.work_dir, "out_check_fail")
        env = self._base_env()
        env["FAIL_CHECK_BENCH"] = "1"
        proc = subprocess.run(
            [
                "bash",
                os.path.join(self.scripts_pbs_dir, "qsub_local.sh"),
                "-v",
                f"OUT_DIR={out_dir},BENCHES=his,CONFIGS=adaptive,RUNS=1,CHECK=1,MONITOR=0",
                os.path.join(self.scripts_pbs_dir, "paper_n1.pbs"),
            ],
            cwd=self.work_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + "\n" + proc.stderr)
        self.assertIn("no measured run was started", proc.stdout + proc.stderr)
        self.assertFalse(
            os.path.exists(os.path.join(out_dir, "his", "double", "n1", "adaptive", "run_1.log"))
        )

    def test_paper_prepare_reuses_existing_paper_profile(self):
        existing_profiles = os.path.join(self.work_dir, "results", "paper", "profiles")
        os.makedirs(existing_profiles, exist_ok=True)
        existing_profile = os.path.join(existing_profiles, "n3.txt")
        with open(existing_profile, "w", encoding="utf-8") as fh:
            fh.write("Max_Volume_Bytes\tm\tb\n1024\t1e-9\t1e-5\n")
        out_dir = os.path.join(self.work_dir, "results", "paper_v2")
        proc = subprocess.run(
            [
                "bash",
                os.path.join(self.scripts_pbs_dir, "qsub_local.sh"),
                "-v",
                f"OUT_DIR={out_dir},BENCHES=his,CONFIGS=adaptive,RUNS=1,CHECK=0,MONITOR=0",
                os.path.join(self.scripts_pbs_dir, "paper_n3.pbs"),
            ],
            cwd=self.work_dir,
            env=self._base_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        copied_profile = os.path.join(out_dir, "profiles", "n3.txt")
        self.assertTrue(os.path.isfile(copied_profile))
        with open(copied_profile, encoding="utf-8") as fh:
            self.assertIn("1024\t1e-9\t1e-5", fh.read())
        self.assertFalse(os.path.exists(self.profiler_log))

    def test_paper_stats_orders_adaptive_after_dynamic_profiled(self):
        stats_root = os.path.join(self.work_dir, "stats_order")
        for cfg, val in (("adaptive", "2.0"), ("dynamic_profiled", "3.0"), ("off", "4.0")):
            cfg_dir = os.path.join(stats_root, "his", "double", "n3", cfg)
            os.makedirs(cfg_dir, exist_ok=True)
            with open(os.path.join(cfg_dir, "info.txt"), "w", encoding="utf-8") as fh:
                fh.write("iterations=100 runs=1\n")
            with open(os.path.join(cfg_dir, "timings.txt"), "w", encoding="utf-8") as fh:
                fh.write(f"{val}\n")
        proc = subprocess.run(
            ["bash", os.path.join(self.scripts_pbs_dir, "paper_stats.sh"), stats_root],
            cwd=self.work_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        with open(os.path.join(stats_root, "stats.csv"), encoding="utf-8") as fh:
            rows = [line.split(",")[3] for line in fh.read().splitlines()[1:] if line.strip()]
        self.assertEqual(rows, ["off", "dynamic_profiled", "adaptive"])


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
        self.assertIn("at least 2 distinct hosts", proc.stderr)

    def test_dynamic_arbitrary_nodes_and_overrides_in_run_benchmark_job(self):
        nodefile = os.path.join(self.work_dir, "arbitrary_nodefile")
        with open(nodefile, "w", encoding="utf-8") as fh:
            fh.write("node-a\n" * 3 + "node-b\n" * 3 + "node-c[0]\n" * 2)

        def run_with_env(out_name, extra_env):
            if os.path.exists(self.call_log):
                os.remove(self.call_log)
            out_dir = os.path.join(self.work_dir, out_name)
            env = os.environ.copy()
            env["PATH"] = self.mock_bin_dir + os.pathsep + env.get("PATH", "")
            env["PBS_O_WORKDIR"] = self.work_dir
            env["PBS_NODEFILE"] = nodefile
            env["PBS_JOBID"] = "dyn.1"
            env["HARMONY_ROOT"] = self.work_dir
            env["MODULES"] = ""
            env["LAUNCHER"] = "mpirun -np 8"
            env["OUT_DIR"] = out_dir
            env["BENCH_BENCHMARKS"] = "his"
            env["BENCH_POLICIES"] = "adaptive"
            env["BENCH_SCALES"] = "small"
            env["BENCH_REPETITIONS"] = "1"
            env["BENCH_ITERATIONS"] = "5"
            env["BENCH_SEEDS"] = "42"
            env["BENCH_NPS"] = "2 4 8"
            env.update(extra_env)
            proc = subprocess.run(
                ["bash", os.path.join(self.scripts_pbs_dir, "run_benchmark_job.sh"), "balance_modes"],
                cwd=self.work_dir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            return proc, out_dir

        # 1. Arbitrary hosts derived automatically (no EXPECTED_HOSTS / PRIMARY_HOST / PREFLIGHT_PAIRS).
        proc, out_dir = run_with_env("out_arb_auto", {})
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("Preflight on -np 2 (node-a,node-b", proc.stdout)
        self.assertIn("Preflight on -np 2 (node-a,node-c", proc.stdout)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "topo_metrics_cluster.json")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "topo_metrics_cluster_node-c.json")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "np-8", "small", "run_manifest.json")))

        # 2. Matching EXPECTED_HOSTS with exact :COUNT and PRIMARY_HOST override.
        proc, out_dir = run_with_env(
            "out_arb_expected",
            {
                "EXPECTED_HOSTS": "node-a:3,node-b:3,node-c:2",
                "PRIMARY_HOST": "node-b",
            },
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("Preflight on -np 2 (node-b,node-a", proc.stdout)
        self.assertIn("Preflight on -np 2 (node-b,node-c", proc.stdout)

        # 3. Explicit PREFLIGHT_PAIRS runs only the requested pair(s).
        proc, out_dir = run_with_env(
            "out_arb_pairs",
            {"PREFLIGHT_PAIRS": "node-b:node-c"},
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("Preflight on -np 2 (node-b,node-c", proc.stdout)
        self.assertNotIn("Preflight on -np 2 (node-a,node-b", proc.stdout)

        # 4. Mismatched EXPECTED_HOSTS fails clearly.
        proc, _ = run_with_env(
            "out_arb_mismatch",
            {"EXPECTED_HOSTS": "node-a:3,node-b:3,node-missing:2"},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("hosts mismatch", proc.stderr)

        # 5. Mismatched EXPECTED_HOSTS slot count fails clearly.
        proc, _ = run_with_env(
            "out_arb_count_mismatch",
            {"EXPECTED_HOSTS": "node-a:4,node-b:2,node-c:2"},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("slot count mismatch", proc.stderr)

        # 6. Missing PRIMARY_HOST fails clearly.
        proc, _ = run_with_env(
            "out_arb_bad_primary",
            {"PRIMARY_HOST": "node-missing"},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("PRIMARY_HOST", proc.stderr)

        # 7. Missing host in PREFLIGHT_PAIRS fails clearly.
        proc, _ = run_with_env(
            "out_arb_bad_pair",
            {"PREFLIGHT_PAIRS": "node-a:node-missing"},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not found in PBS allocation", proc.stderr)

        # 8. Single non-local host allowed when explicitly declared in EXPECTED_HOSTS.
        solo_nodefile = os.path.join(self.work_dir, "solo_nodefile")
        with open(solo_nodefile, "w", encoding="utf-8") as fh:
            fh.write("node-solo\n" * 8)
        env = os.environ.copy()
        env["PATH"] = self.mock_bin_dir + os.pathsep + env.get("PATH", "")
        env["PBS_O_WORKDIR"] = self.work_dir
        env["PBS_NODEFILE"] = solo_nodefile
        env["PBS_JOBID"] = "solo.1"
        env["HARMONY_ROOT"] = self.work_dir
        env["MODULES"] = ""
        env["LAUNCHER"] = "mpirun -np 8"
        env["OUT_DIR"] = os.path.join(self.work_dir, "out_solo_ok")
        env["EXPECTED_HOSTS"] = "node-solo:8"
        env["BENCH_BENCHMARKS"] = "his"
        env["BENCH_POLICIES"] = "adaptive"
        env["BENCH_SCALES"] = "small"
        env["BENCH_REPETITIONS"] = "1"
        env["BENCH_ITERATIONS"] = "5"
        env["BENCH_SEEDS"] = "42"
        env["BENCH_NPS"] = "2"
        proc = subprocess.run(
            ["bash", os.path.join(self.scripts_pbs_dir, "run_benchmark_job.sh"), "balance_modes"],
            cwd=self.work_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("Preflight on -np 2 (node-solo,node-solo", proc.stdout)

    def test_rank_wrapper_mig_message_is_generic(self):
        with open(os.path.join(SCRIPTS_PBS_DIR, "rank_wrapper.sh"), encoding="utf-8") as fh:
            content = fh.read()
        self.assertNotIn("compute-1-0", content)
        self.assertIn("vnode=<host>[0]", content)


class TestSubmitPbsHelper(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(prefix="test_submit_pbs_")
        self.work_dir = self.tmpdir.name
        self.submit_pbs = os.path.join(SCRIPTS_PBS_DIR, "submit_pbs.sh")
        self.fake_script = os.path.join(self.work_dir, "dummy.pbs")
        with open(self.fake_script, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/bash\nexit 0\n")
        self.qsub_log = os.path.join(self.work_dir, "qsub.log")
        self.fake_qsub = os.path.join(self.work_dir, "fake_qsub")
        with open(self.fake_qsub, "w", encoding="utf-8") as fh:
            fh.write(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "{self.qsub_log}"\n')
        os.chmod(self.fake_qsub, 0o755)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_dry_run_hosts_and_overrides_without_submitting(self):
        env = os.environ.copy()
        env.update(
            {
                "HOSTS": "node-alpha:mpiprocs=3:mem=28gb,node-beta:mpiprocs=3:mem=6gb,node-gamma[0]:mpiprocs=2:mem=32gb",
                "NCPUS": "16",
                "NGPUS": "1",
                "PLACE": "scatter",
                "WALLTIME": "01:00:00",
                "JOB_NAME": "dyn_test",
                "QSUB_BIN": self.fake_qsub,
                "DRY_RUN": "1",
            }
        )
        proc = subprocess.run(
            ["bash", self.submit_pbs, "--var", "BENCH_NPS=2 4 8", self.fake_script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertFalse(os.path.exists(self.qsub_log), "--dry-run must not invoke qsub")
        expected_select = (
            "select=1:host=node-alpha:ncpus=16:ngpus=1:mem=28gb:mpiprocs=3"
            "+1:host=node-beta:ncpus=16:ngpus=1:mem=6gb:mpiprocs=3"
            "+1:vnode=node-gamma[0]:ncpus=16:ngpus=1:mem=32gb:mpiprocs=2"
        )
        parsed_cmd = shlex.split(proc.stdout.strip())
        self.assertEqual(parsed_cmd[0], self.fake_qsub)
        self.assertIn(expected_select, parsed_cmd)
        self.assertIn("place=scatter", parsed_cmd)
        self.assertIn("walltime=01:00:00", parsed_cmd)
        self.assertIn("BENCH_NPS=2 4 8", parsed_cmd)
        self.assertNotIn("compute-1-0", proc.stdout)
        self.assertNotIn("compute-1-1", proc.stdout)

    def test_verbatim_select_executes_qsub(self):
        select = "1:host=node-x:ncpus=8:ngpus=1:mpiprocs=1+1:host=node-y:ncpus=8:ngpus=1:mpiprocs=1"
        proc = subprocess.run(
            [
                "bash",
                self.submit_pbs,
                "--qsub",
                self.fake_qsub,
                "--select",
                select,
                "--place",
                "free",
                "-v",
                "BENCHES=his",
                self.fake_script,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertTrue(os.path.isfile(self.qsub_log))
        with open(self.qsub_log, encoding="utf-8") as fh:
            argv = fh.read().splitlines()
        self.assertEqual(
            argv,
            ["-l", f"select={select}", "-l", "place=free", "-v", "BENCHES=his", self.fake_script],
        )

    def test_anonymous_chunks_and_conflict_rejection(self):
        proc = subprocess.run(
            [
                "bash",
                self.submit_pbs,
                "--dry-run",
                "--chunks",
                "2",
                "--ncpus",
                "8",
                "--ngpus",
                "1",
                "--mpiprocs",
                "1",
                self.fake_script,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("select=2:ncpus=8:ngpus=1:mpiprocs=1", proc.stdout)

        bad = subprocess.run(
            [
                "bash",
                self.submit_pbs,
                "--dry-run",
                "--hosts",
                "node-a,node-b",
                "--select",
                "2:ncpus=4",
                self.fake_script,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("at most one of", bad.stderr)


if __name__ == "__main__":
    unittest.main()
