#!/usr/bin/env python3
"""
Unit and integration tests for the PBS Super Job script (scripts/pbs/job_harmony_super.pbs).
Verifies:
  - Bash syntax validity (bash -n)
  - Required PBS directives (name, output, walltime, vnodes chunks, place)
  - Integration with scripts/pbs/job_env.sh and scripts/pbs/rank_wrapper.sh (MIG rejection)
  - LIMC module loading rules (no module purge, correct module defaults)
  - Prebuilt binary verification (bin/ and tests/bin/, fail fast citing ./build.sh all)
  - Nodefile slot count verification (exactly 2 slots)
  - Shared 60-second Preflight Verification timeout budget
  - Pipeline execution, configurable iterations, sample/analyzer exit propagation
  - Finite-output verification in benchmarks/benchmark_common.hpp, kneighbor.cpp, leanmd.cpp
"""

import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JOB_SCRIPT_PATH = os.path.join(ROOT_DIR, "scripts", "pbs", "job_harmony_super.pbs")
MOCK_LAUNCHER_PATH = os.path.join(ROOT_DIR, "tests", "mock_cluster_launcher.py")
BENCHMARK_COMMON_HPP = os.path.join(ROOT_DIR, "benchmarks", "benchmark_common.hpp")
KNEIGHBOR_CPP_PATH = os.path.join(ROOT_DIR, "benchmarks", "kneighbor.cpp")
LEANMD_CPP_PATH = os.path.join(ROOT_DIR, "benchmarks", "leanmd.cpp")


class TestSuperJobScriptDirectivesAndSyntax(unittest.TestCase):
    """Verifies static properties of job_harmony_super.pbs."""

    def test_file_exists(self):
        """scripts/pbs/job_harmony_super.pbs must exist and root copy must not."""
        self.assertTrue(os.path.isfile(JOB_SCRIPT_PATH), f"Expected {JOB_SCRIPT_PATH}")
        self.assertFalse(os.path.exists(os.path.join(ROOT_DIR, "job_harmony_super.pbs")))

    def test_bash_syntax(self):
        """job_harmony_super.pbs must have valid bash syntax."""
        proc = subprocess.run(["bash", "-n", JOB_SCRIPT_PATH], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(proc.returncode, 0, f"bash -n failed:\n{proc.stderr}")

    def test_pbs_directives(self):
        """Verifies required PBS directives in job_harmony_super.pbs."""
        with open(JOB_SCRIPT_PATH, "r", encoding="utf-8") as f:
            directives = " ".join(line.strip() for line in f if line.startswith("#PBS"))

        self.assertIn("#PBS -N harmony_super", directives)
        self.assertIn("#PBS -j oe", directives)
        self.assertIn("#PBS -o harmony_super.out", directives)
        self.assertIn("#PBS -l walltime=02:00:00", directives)
        self.assertIn("#PBS -l place=free", directives)
        expected_select = (
            "#PBS -l select=1:ncpus=4:mpiprocs=1:mem=8gb:ngpus=1:vnode=compute-1-0[0]"
            "+1:ncpus=4:mpiprocs=1:mem=8gb:ngpus=1:vnode=compute-1-1[0]"
        )
        self.assertIn(expected_select, directives)

    def test_module_loading_and_pbs_env_integration(self):
        """Verifies no module purge, LIMC module defaults, and job_env.sh / rank_wrapper.sh integration."""
        with open(JOB_SCRIPT_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertFalse(
            re.search(r"^\s*module\s+purge", content, re.MULTILINE),
            "job_harmony_super.pbs must not execute 'module purge'",
        )
        self.assertIn("scripts/pbs/job_env.sh", content)
        self.assertIn("scripts/pbs/rank_wrapper.sh", content)
        self.assertIn("--check-gpus", content)
        self.assertIn("gnu13/13.2.0", content)
        self.assertIn("openmpi5/5.0.5", content)
        self.assertIn("prun/2.2", content)
        self.assertIn('MODULES="${MODULES-gnu13/13.2.0 openmpi5/5.0.5 prun/2.2}"', content)
        self.assertIn("OUT_DIR:-", content)

    def test_analyzer_invocation_not_masked(self):
        """job_harmony_super.pbs must not mask analyze_super_matrix.py with || true."""
        with open(JOB_SCRIPT_PATH, "r", encoding="utf-8") as f:
            content = f.read()
        analyzer_lines = [l for l in content.splitlines() if "analyze_super_matrix.py" in l]
        self.assertTrue(analyzer_lines, "Expected analyze_super_matrix.py invocation")
        self.assertNotIn("|| true", analyzer_lines[0])
        self.assertIn("analyzer_exit_code", content)

    def test_configurable_iterations_and_skip_preflight_propagation(self):
        """Passes --iterations "$bench_iterations" to runner/analyzer and --skip-preflight to runner."""
        with open(JOB_SCRIPT_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertRegex(content, r'bench_iterations="\$\{BENCH_ITERATIONS:-100\}"')
        runner_match = re.search(r'run_super_matrix\.sh.*?(?:(?:\n\s*--[^\n]+)+)', content)
        self.assertIsNotNone(runner_match)
        self.assertIn('--iterations "$bench_iterations"', runner_match.group(0))
        self.assertIn("--skip-preflight", runner_match.group(0))

        analyzer_match = re.search(r'analyze_super_matrix\.py.*?(?:(?:\n\s*--[^\n]+)+)', content)
        self.assertIsNotNone(analyzer_match)
        self.assertIn('--iterations "$bench_iterations"', analyzer_match.group(0))

    def test_preflight_budget_defaults_to_60_seconds_total(self):
        with open(JOB_SCRIPT_PATH, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("PREFLIGHT_BUDGET_SECONDS:-60", content)
        self.assertNotIn("timeout 60s", content)


class TestSuperJobExecution(unittest.TestCase):
    """Dynamic execution tests for job_harmony_super.pbs with mock cluster environment."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_super_job_")
        self.mock_bin_dir = os.path.join(self.temp_dir, "mock_tools")
        self.bin_dir = os.path.join(self.temp_dir, "bin")
        self.tests_bin_dir = os.path.join(self.temp_dir, "tests", "bin")
        os.makedirs(self.mock_bin_dir, exist_ok=True)
        os.makedirs(self.bin_dir, exist_ok=True)
        os.makedirs(self.tests_bin_dir, exist_ok=True)

        shutil.copytree(os.path.join(ROOT_DIR, "scripts"), os.path.join(self.temp_dir, "scripts"))

        self.nodefile = os.path.join(self.temp_dir, "pbs_nodefile")
        with open(self.nodefile, "w", encoding="utf-8") as f:
            f.write("compute-1-0\ncompute-1-1\n")

        self.mock_module = os.path.join(self.mock_bin_dir, "module")
        with open(self.mock_module, "w", encoding="utf-8") as f:
            f.write("#!/bin/sh\nexit 0\n")
        os.chmod(self.mock_module, 0o755)

        self.mock_prun = os.path.join(self.mock_bin_dir, "prun")
        with open(self.mock_prun, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/sh\nexec python3 "{MOCK_LAUNCHER_PATH}" "$@"\n')
        os.chmod(self.mock_prun, 0o755)

        self.env = os.environ.copy()
        self.env["PATH"] = f"{self.mock_bin_dir}:{self.env.get('PATH', '')}"
        self.env["PBS_O_WORKDIR"] = self.temp_dir
        self.env["PBS_NODEFILE"] = self.nodefile
        self.env["PBS_JOBID"] = "12345.headnode"
        self.env["HARMONY_ROOT"] = self.temp_dir

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_prebuilt_binaries(self, root_bins=None, include_halo=True):
        """Creates dummy prebuilt binaries in bin/ and tests/bin/."""
        if root_bins is None:
            root_bins = ["topo_probe", "kneighbor", "leanmd"]
        for b in root_bins:
            p = os.path.join(self.bin_dir, b)
            with open(p, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(p, 0o755)
        if include_halo:
            halo = os.path.join(self.tests_bin_dir, "test_async_halo_opencl")
            with open(halo, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(halo, 0o755)

    def _run_job_script(self, custom_env=None, env_override=False):
        if env_override and custom_env is not None:
            run_env = custom_env.copy()
        else:
            run_env = self.env.copy()
            if custom_env:
                run_env.update(custom_env)
        return subprocess.run(
            ["bash", JOB_SCRIPT_PATH],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.temp_dir,
            env=run_env,
        )

    def test_missing_pbs_env_vars_fails(self):
        """Job script must fail if PBS_O_WORKDIR or PBS_NODEFILE is missing."""
        for key in ("PBS_O_WORKDIR", "PBS_NODEFILE"):
            bad_env = self.env.copy()
            del bad_env[key]
            proc = self._run_job_script(bad_env, env_override=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(key, proc.stderr + proc.stdout)

    def test_invalid_nodefile_slot_count_fails(self):
        """Job script must fail if PBS_NODEFILE does not contain exactly 2 slots."""
        with open(self.nodefile, "w", encoding="utf-8") as f:
            f.write("compute-1-0\n")
        self._create_prebuilt_binaries()
        proc = self._run_job_script()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("two", (proc.stderr + proc.stdout).lower())

    def test_missing_prebuilt_binaries_fails_fast(self):
        """Job script must fail fast if prebuilt binaries are missing, citing build.sh."""
        proc = self._run_job_script()
        self.assertNotEqual(proc.returncode, 0)
        combined = proc.stderr + proc.stdout
        self.assertIn("Missing", combined)
        self.assertIn("build.sh", combined)

    def test_missing_single_binary_fails(self):
        """Job script must fail if any required binary (including test_async_halo_opencl) is missing."""
        self._create_prebuilt_binaries(["topo_probe", "kneighbor", "leanmd"], include_halo=False)
        proc = self._run_job_script()
        self.assertNotEqual(proc.returncode, 0)
        combined = proc.stderr + proc.stdout
        self.assertIn("test_async_halo_opencl", combined)
        self.assertIn("build.sh", combined)

    def test_mig_instance_rejected_via_rank_wrapper(self):
        """When rank_wrapper.sh detects a MIG instance, Super Job aborts before preflight/benchmarks."""
        self._create_prebuilt_binaries()
        proc = self._run_job_script({"MOCK_MIG_DETECTED": "1"})
        self.assertNotEqual(proc.returncode, 0)
        combined = proc.stderr + proc.stdout
        self.assertIn("MIG", combined)
        self.assertNotIn("Executing Super Matrix Benchmark", combined)

    def test_preflight_failures_and_asymmetric_topologies_abort(self):
        """Topo probe failure, halo failure, asymmetric GPUs, and 2+0 topology all abort preflight."""
        self._create_prebuilt_binaries()
        for env_flag, expected_msg in (
            ({"MOCK_FAIL_TOPO_PROBE": "1"}, "Preflight"),
            ({"MOCK_FAIL_PREFLIGHT_HALO": "1"}, "Asynchronous halo test preflight failed"),
            ({"MOCK_ASYMMETRIC_GPUS": "1"}, "Asynchronous halo test preflight failed"),
            ({"MOCK_ASYMMETRIC_TOPO": "1"}, "Preflight error: per-rank OpenCL GPU counts"),
        ):
            proc = self._run_job_script(env_flag)
            self.assertNotEqual(proc.returncode, 0, f"Expected failure for {env_flag}")
            self.assertIn(expected_msg, proc.stderr + proc.stdout)
            self.assertNotIn("Executing Super Matrix Benchmark", proc.stderr + proc.stdout)

    def test_preflight_budget_is_shared_across_steps(self):
        """Topo probe and halo test share one preflight deadline."""
        self._create_prebuilt_binaries()
        started = time.monotonic()
        proc = self._run_job_script(
            {"PREFLIGHT_BUDGET_SECONDS": "3", "MOCK_SLEEP_TOPO": "2", "MOCK_SLEEP_HALO": "2"}
        )
        elapsed = time.monotonic() - started
        output = proc.stderr + proc.stdout
        self.assertNotEqual(proc.returncode, 0, output)
        self.assertNotIn("Executing Super Matrix Benchmark", output)
        self.assertLess(elapsed, 3.9, f"preflight overran shared 3s budget ({elapsed:.1f}s)")

    def test_successful_mock_pipeline_execution(self):
        """Super Job runs preflight, matrix runner, and dual-format analyzer producing all artifacts."""
        self._create_prebuilt_binaries()
        shutil.copytree(os.path.join(ROOT_DIR, "benchmarks"), os.path.join(self.temp_dir, "benchmarks"))

        proc = self._run_job_script({"BENCH_SEEDS": "42", "BENCH_ITERATIONS": "5"})
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        expected_out = os.path.join(self.temp_dir, "results", "variance_run_12345.headnode")
        self.assertTrue(os.path.isfile(os.path.join(expected_out, "SUPER_JOB_REPORT.md")))
        self.assertTrue(os.path.isfile(os.path.join(expected_out, "topo_metrics_cluster.json")))

        with open(os.path.join(expected_out, "super_matrix_summary.csv"), newline="", encoding="utf-8") as f:
            s_rows = list(csv.DictReader(f))
        self.assertGreater(len(s_rows), 0)
        for r in s_rows:
            self.assertEqual(r["status"], "SUCCESS")

        with open(os.path.join(expected_out, "super_matrix_paired.csv"), newline="", encoding="utf-8") as f:
            p_rows = list(csv.DictReader(f))
        self.assertGreater(len(p_rows), 0)

    def test_sample_failure_propagates_exit_code_and_runs_postprocessing(self):
        """When a matrix sample fails, Super Job exits 1 but still runs post-processing."""
        self._create_prebuilt_binaries()
        shutil.copytree(os.path.join(ROOT_DIR, "benchmarks"), os.path.join(self.temp_dir, "benchmarks"))

        fail_marker = os.path.join(self.temp_dir, "fail_once.marker")
        proc = self._run_job_script({"BENCH_SEEDS": "42", "BENCH_ITERATIONS": "5", "MOCK_FAIL_ONCE_FILE": fail_marker})
        self.assertEqual(proc.returncode, 1)

        expected_out = os.path.join(self.temp_dir, "results", "variance_run_12345.headnode")
        self.assertTrue(os.path.isfile(os.path.join(expected_out, "SUPER_JOB_REPORT.md")))

    def test_analyzer_failure_propagates_exit_code(self):
        """When post-processing analyzer fails, Super Job exits 1."""
        self._create_prebuilt_binaries()
        shutil.copytree(os.path.join(ROOT_DIR, "benchmarks"), os.path.join(self.temp_dir, "benchmarks"))

        analyzer_script = os.path.join(self.temp_dir, "benchmarks", "analyze_super_matrix.py")
        with open(analyzer_script, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env python3\nimport sys\nsys.stderr.write('Mock analyzer failed\\n')\nsys.exit(1)\n")
        os.chmod(analyzer_script, 0o755)

        proc = self._run_job_script({"BENCH_SEEDS": "42", "BENCH_ITERATIONS": "5"})
        self.assertEqual(proc.returncode, 1)
        self.assertIn("analyzer failed", (proc.stderr + proc.stdout).lower())

    def test_multiword_launcher_executes_properly(self):
        """Multi-word LAUNCHER (e.g. 'env MOCK_MULTIWORD=1 prun') must word-split cleanly without failing."""
        self._create_prebuilt_binaries()
        shutil.copytree(os.path.join(ROOT_DIR, "benchmarks"), os.path.join(self.temp_dir, "benchmarks"))

        proc = self._run_job_script({
            "LAUNCHER": "env MOCK_MULTIWORD_FLAG=1 prun",
            "BENCH_SEEDS": "42",
            "BENCH_ITERATIONS": "5",
        })
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        expected_out = os.path.join(self.temp_dir, "results", "variance_run_12345.headnode")
        self.assertTrue(os.path.isfile(os.path.join(expected_out, "SUPER_JOB_REPORT.md")))

    def test_empty_modules_skips_module_load_and_unset_uses_defaults(self):
        """Explicit MODULES='' must skip module loading; unset MODULES loads cluster defaults."""
        self._create_prebuilt_binaries()
        shutil.copytree(os.path.join(ROOT_DIR, "benchmarks"), os.path.join(self.temp_dir, "benchmarks"))
        module_log = os.path.join(self.temp_dir, "module.log")
        with open(self.mock_module, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/sh\necho "$*" >> "{module_log}"\nexit 0\n')
        os.chmod(self.mock_module, 0o755)

        proc_empty = self._run_job_script({
            "MODULES": "",
            "BENCH_SEEDS": "42",
            "BENCH_ITERATIONS": "5",
        })
        self.assertEqual(proc_empty.returncode, 0, proc_empty.stdout + "\n" + proc_empty.stderr)
        if os.path.exists(module_log):
            with open(module_log, encoding="utf-8") as f:
                logged = f.read()
            self.assertNotIn("load ", logged, f"Expected no module load when MODULES='', got: {logged}")

        unset_env = self.env.copy()
        unset_env.pop("MODULES", None)
        unset_env["BENCH_SEEDS"] = "42"
        unset_env["BENCH_ITERATIONS"] = "5"
        proc_unset = self._run_job_script(unset_env, env_override=True)
        self.assertEqual(proc_unset.returncode, 0, proc_unset.stdout + "\n" + proc_unset.stderr)
        combined = proc_unset.stdout + proc_unset.stderr
        self.assertTrue(
            os.path.exists(module_log),
            f"Expected mock module binary to be invoked when MODULES is unset; output:\n{combined}",
        )
        with open(module_log, encoding="utf-8") as f:
            logged = f.read()
        self.assertIn("load gnu13/13.2.0 openmpi5/5.0.5 prun/2.2", logged)

    def test_out_dir_overrides_output_directory(self):
        """OUT_DIR must override default results/variance_run_<jobid>."""
        self._create_prebuilt_binaries()
        shutil.copytree(os.path.join(ROOT_DIR, "benchmarks"), os.path.join(self.temp_dir, "benchmarks"))
        custom_out = os.path.join(self.temp_dir, "custom_super_out")
        proc = self._run_job_script({
            "OUT_DIR": custom_out,
            "BENCH_SEEDS": "42",
            "BENCH_ITERATIONS": "5",
        })
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertTrue(os.path.isfile(os.path.join(custom_out, "SUPER_JOB_REPORT.md")))
        default_out = os.path.join(self.temp_dir, "results", "variance_run_12345.headnode")
        self.assertFalse(os.path.exists(default_out))

    def test_qsub_local_execution_with_mock_mpirun(self):
        """scripts/pbs/job_harmony_super.pbs must execute end-to-end via scripts/pbs/qsub_local.sh."""
        self._create_prebuilt_binaries()
        shutil.copytree(os.path.join(ROOT_DIR, "benchmarks"), os.path.join(self.temp_dir, "benchmarks"))
        local_job = os.path.join(self.temp_dir, "scripts", "pbs", "job_harmony_super.pbs")
        shutil.copy2(JOB_SCRIPT_PATH, local_job)

        mock_mpirun = os.path.join(self.mock_bin_dir, "mpirun")
        mpirun_log = os.path.join(self.temp_dir, "mpirun.log")
        with open(mock_mpirun, "w", encoding="utf-8") as f:
            f.write(
                f'#!/bin/sh\n'
                f'echo "$*" >> "{mpirun_log}"\n'
                f'while [ $# -gt 0 ]; do\n'
                f'  case "$1" in\n'
                f'    --allow-run-as-root|--oversubscribe) shift ;;\n'
                f'    -np|-n) shift 2 ;;\n'
                f'    *) break ;;\n'
                f'  esac\n'
                f'done\n'
                f'exec python3 "{MOCK_LAUNCHER_PATH}" "$@"\n'
            )
        os.chmod(mock_mpirun, 0o755)

        module_log = os.path.join(self.temp_dir, "module_qsub.log")
        with open(self.mock_module, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/sh\necho "$*" >> "{module_log}"\nexit 0\n')
        os.chmod(self.mock_module, 0o755)

        custom_out = os.path.join(self.temp_dir, "qsub_super_out")
        qsub_env = os.environ.copy()
        qsub_env["PATH"] = f"{self.mock_bin_dir}:{qsub_env.get('PATH', '')}"
        qsub_env["HARMONY_ROOT"] = self.temp_dir
        qsub_env.pop("LAUNCHER", None)
        qsub_env.pop("MODULES", None)
        proc = subprocess.run(
            [
                "bash",
                os.path.join(self.temp_dir, "scripts", "pbs", "qsub_local.sh"),
                "-v",
                f"OUT_DIR={custom_out},BENCH_SEEDS=42,BENCH_ITERATIONS=5",
                local_job,
            ],
            cwd=self.temp_dir,
            env=qsub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertTrue(os.path.isfile(os.path.join(custom_out, "SUPER_JOB_REPORT.md")))
        if os.path.exists(module_log):
            with open(module_log, encoding="utf-8") as f:
                self.assertNotIn("load ", f.read())
        with open(mpirun_log, encoding="utf-8") as f:
            self.assertIn("-np 2", f.read())


class TestBenchmarkNumericalVerification(unittest.TestCase):
    """Verifies that refactored benchmarks check std::isfinite via benchmark_common.hpp."""

    def test_sources_use_verify_finite_and_close_and_isolate_loop_time(self):
        with open(BENCHMARK_COMMON_HPP, "r", encoding="utf-8") as f:
            common_src = f.read()
        self.assertIn("verify_finite_and_close", common_src)
        self.assertIn("std::isfinite(actual) && std::isfinite(expected)", common_src)

        for path in (KNEIGHBOR_CPP_PATH, LEANMD_CPP_PATH):
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("harmony_bench::verify_finite_and_close", src)
            self.assertIn("loop_time_s", src)

    def test_python_finite_mismatch_contract(self):
        def accept(actual: float, expected: float) -> bool:
            return math.isfinite(actual) and math.isfinite(expected) and abs(actual - expected) <= 1e-5

        self.assertTrue(accept(1.0, 1.0))
        self.assertFalse(accept(float("nan"), 1.0))
        self.assertFalse(accept(1.0, float("nan")))
        self.assertFalse(accept(float("inf"), float("inf")))
        self.assertFalse(accept(float("-inf"), 1.0))


class TestPolicyComparisonMode(unittest.TestCase):
    """Tests run_super_matrix.sh + analyze_super_matrix.py adaptive policy comparison mode."""

    def test_policy_mode_dry_run_validates_examples_and_policies(self):
        with tempfile.TemporaryDirectory(prefix="test_policy_dry_") as tmp:
            bin_dir = os.path.join(tmp, "bin")
            ex_dir = os.path.join(tmp, "examples")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(bin_dir, exist_ok=True)
            for rel in (
                os.path.join(bin_dir, "topo_probe"),
                os.path.join(bin_dir, "kneighbor"),
                os.path.join(bin_dir, "test_async_halo_opencl"),
                os.path.join(ex_dir, "his", "bin", "his"),
                os.path.join(ex_dir, "cardiac_tissue", "bin", "cardiac_tissue"),
                os.path.join(ex_dir, "stencil2d", "bin", "stencil2d"),
            ):
                os.makedirs(os.path.dirname(rel), exist_ok=True)
                with open(rel, "w", encoding="utf-8") as fh:
                    fh.write("#!/usr/bin/env bash\nexit 0\n")
                os.chmod(rel, 0o755)

            proc = subprocess.run(
                [
                    "bash", os.path.join(ROOT_DIR, "benchmarks", "run_super_matrix.sh"),
                    "--bin-dir", bin_dir,
                    "--examples-dir", ex_dir,
                    "--output-dir", out_dir,
                    "--benchmarks", "kneighbor,his,ocean,cardiac",
                    "--policies", "dynamic_threshold,dynamic_profiled,adaptive",
                    "--algos", "erad",
                    "--repetitions", "2",
                    "--scale", "small",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("Policy Comparison Mode", proc.stdout)
            self.assertIn("policy_summary.csv", proc.stdout)
            self.assertIn("policy_paired.csv", proc.stdout)

    def test_policy_mode_runs_and_analyzes_adaptive_and_baselines(self):
        import json

        with tempfile.TemporaryDirectory(prefix="test_policy_exec_") as tmp:
            bin_dir = os.path.join(tmp, "bin")
            ex_dir = os.path.join(tmp, "examples")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(bin_dir, exist_ok=True)

            fake_bin = (
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "args = sys.argv[1:]\n"
                "def opt(name, default=''):\n"
                "    return args[args.index(name) + 1] if name in args else default\n"
                "name = os.path.basename(sys.argv[0])\n"
                "pol = opt('--balance-mode', 'adaptive')\n"
                "strat = opt('--balance-strategy', '')\n"
                "if strat and pol == 'dynamic':\n"
                "    pol = f'dynamic_{strat}'\n"
                "wall = 1.0 if pol == 'adaptive' else (2.0 if pol == 'dynamic_threshold' else 1.5)\n"
                "rep_csv = opt('--report-csv')\n"
                "if rep_csv:\n"
                "    with open(rep_csv, 'w', encoding='utf-8') as f:\n"
                "        f.write('#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,balance_attempts,balance_applied,bytes_moved,migration_s\\n')\n"
                "        f.write(f'run,{wall},5,2,2,0,0,1,1,4096,0.01\\n')\n"
                "out_csv = opt('--output-csv')\n"
                "if out_csv:\n"
                "    with open(out_csv, 'w', encoding='utf-8') as f:\n"
                "        f.write('iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\\n')\n"
                "        for i in range(5):\n"
                "            f.write(f'{i},{wall/5:.6f},compute,{1 if i==2 else 0},0.01,gpu_opencl\\n')\n"
                "exec_rep = opt('--execution-report')\n"
                "if exec_rep:\n"
                "    results = {'Checksum': 'abcd1234'} if name == 'his' else {'Verification': 'passed (ref)'}\n"
                "    with open(exec_rep, 'w', encoding='utf-8') as f:\n"
                "        json.dump({\n"
                "            'application': {'name': name, 'results': results},\n"
                "            'run': {'wall_s': wall, 'iterations': 5, 'balancing_applied': 1, 'bytes_migrated': 4096, 'migration_s': 0.01},\n"
                "        }, f)\n"
                "print(f'[{name}] algo=erad mode=gpu_opencl total_time_s={wall:.6f} loop_time_s={wall*0.9:.6f} num_rebalances=1')\n"
            )
            for rel in (
                os.path.join(bin_dir, "topo_probe"),
                os.path.join(bin_dir, "kneighbor"),
                os.path.join(bin_dir, "test_async_halo_opencl"),
                os.path.join(ex_dir, "his", "bin", "his"),
                os.path.join(ex_dir, "cardiac_tissue", "bin", "cardiac_tissue"),
            ):
                os.makedirs(os.path.dirname(rel), exist_ok=True)
                with open(rel, "w", encoding="utf-8") as fh:
                    fh.write(fake_bin)
                os.chmod(rel, 0o755)

            run_proc = subprocess.run(
                [
                    "bash", os.path.join(ROOT_DIR, "benchmarks", "run_super_matrix.sh"),
                    "--bin-dir", bin_dir,
                    "--examples-dir", ex_dir,
                    "--output-dir", out_dir,
                    "--benchmarks", "kneighbor,his,cardiac",
                    "--policies", "dynamic_threshold,dynamic_profiled,adaptive",
                    "--algos", "erad",
                    "--repetitions", "2",
                    "--seeds", "42",
                    "--iterations", "5",
                    "--scale", "small",
                    "--launcher", "none",
                    "--skip-preflight",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run_proc.returncode, 0, run_proc.stdout + "\n" + run_proc.stderr)

            with open(os.path.join(out_dir, "run_manifest.json"), encoding="utf-8") as fh:
                manifest = json.load(fh)
            self.assertEqual(manifest["parameters"]["mode"], "policy_comparison")
            aba_b_logs = [
                r["log_file"] for r in manifest["runs"]
                if r["stage"] == "aba" and r["aba_slot"] == "B"
            ]
            self.assertEqual(len(aba_b_logs), len(set(aba_b_logs)))

            analyze_proc = subprocess.run(
                [
                    "python3", os.path.join(ROOT_DIR, "benchmarks", "analyze_super_matrix.py"),
                    "--output-dir", out_dir,
                    "--iterations", "5",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(analyze_proc.returncode, 0, analyze_proc.stdout + "\n" + analyze_proc.stderr)

            with open(os.path.join(out_dir, "policy_summary.csv"), encoding="utf-8", newline="") as fh:
                s_rows = list(csv.DictReader(fh))
            by_key = {(r["benchmark"], r["policy"]): r for r in s_rows}
            self.assertEqual(int(by_key[("his", "adaptive")]["unverified_count"]), int(by_key[("his", "adaptive")]["n"]))
            self.assertEqual(int(by_key[("cardiac", "adaptive")]["pass_count"]), int(by_key[("cardiac", "adaptive")]["n"]))
            self.assertEqual(int(by_key[("kneighbor", "adaptive")]["pass_count"]), int(by_key[("kneighbor", "adaptive")]["n"]))

            with open(os.path.join(out_dir, "policy_paired.csv"), encoding="utf-8", newline="") as fh:
                p_rows = list(csv.DictReader(fh))
            dt_pairs = [r for r in p_rows if r["baseline_policy"] == "dynamic_threshold" and r["stage"] == "matrix"]
            self.assertTrue(dt_pairs)
            self.assertAlmostEqual(float(dt_pairs[0]["speedup_vs_baseline"]), 2.0, places=3)

            with open(os.path.join(out_dir, "SUPER_JOB_REPORT.md"), encoding="utf-8") as fh:
                report_md = fh.read()
            self.assertIn("## Policy Comparison Summary", report_md)


class TestSplitBenchmarkJobs(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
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

        for name in ("job_env.sh", "rank_wrapper.sh", "run_benchmark_job.sh"):
            dst = os.path.join(self.scripts_pbs_dir, name)
            shutil.copy2(os.path.join(ROOT_DIR, "scripts", "pbs", name), dst)
            os.chmod(dst, 0o755)
        for name in ("run_super_matrix.sh", "analyze_super_matrix.py", "telemetry_probe.sh"):
            dst = os.path.join(self.benchmarks_dir, name)
            shutil.copy2(os.path.join(ROOT_DIR, "benchmarks", name), dst)
            if name.endswith(".sh"):
                os.chmod(dst, 0o755)

        self.nodefile = os.path.join(self.work_dir, "pbs_nodefile")
        with open(self.nodefile, "w", encoding="utf-8") as fh:
            fh.write(
                "compute-0-2\ncompute-0-2\ncompute-0-2\n"
                "compute-3-6\ncompute-3-6\ncompute-3-6\n"
                "compute-1-0[0]\ncompute-1-0[0]\n"
            )

        self.call_log = os.path.join(self.work_dir, "calls.log")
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
                f"""#!/usr/bin/env bash
echo "{rel[-1]} $*" >> "{self.call_log}"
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
    printf '#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,balance_attempts,balance_attempts_applied,bytes_moved\\nrun,0.01,20,2,2,0,0,0,0,0\\n' > "$report"
fi
if [[ -n "$exec_report" ]]; then
    printf '{{"summary":{{"wall_s":0.01}}}}\\n' > "$exec_report"
fi
exit 0
""",
            )

        self.env = os.environ.copy()
        self.env.update({
            "PATH": self.mock_bin_dir + os.pathsep + self.env.get("PATH", ""),
            "PBS_O_WORKDIR": self.work_dir,
            "PBS_NODEFILE": self.nodefile,
            "PBS_JOBID": "999.frontend",
            "HARMONY_ROOT": self.work_dir,
            "MODULES": "",
            "LAUNCHER": "prun",
            "BENCH_ITERATIONS": "20",
            "BENCH_REPETITIONS": "1",
            "BENCH_SEEDS": "123",
            "BENCH_BENCHMARKS": "his",
            "BENCH_POLICIES": "adaptive",
        })

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_exec(self, path, content):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(path, 0o755)

    def test_runner_keeps_default_stats_interval_one(self):
        proc = subprocess.run(
            ["bash", os.path.join(ROOT_DIR, "benchmarks", "run_super_matrix.sh"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--stats-interval <INT>", proc.stdout)
        self.assertIn("(default: 1)", proc.stdout)

    def test_missing_workload_binary_fails_before_preflight(self):
        os.remove(os.path.join(self.examples_dir, "his", "bin", "his"))
        self._write_exec(
            os.path.join(self.mock_bin_dir, "prun"),
            f"""#!/usr/bin/env bash
echo "prun $*" >> "{self.call_log}"
exit 0
""",
        )
        proc = subprocess.run(
            ["bash", os.path.join(self.scripts_pbs_dir, "run_benchmark_job.sh"), "balance_modes"],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Missing prebuilt binary", proc.stderr)
        self.assertIn("his", proc.stderr)
        self.assertFalse(os.path.exists(self.call_log), "prun must not be called when workload binary is missing")

    def test_prun_ignoring_pbs_nodefile_falls_back_to_mpiexec_and_preflights_compute_1_0(self):
        self._write_exec(
            os.path.join(self.mock_bin_dir, "prun"),
            f"""#!/usr/bin/env bash
echo "prun $*" >> "{self.call_log}"
if [[ "$*" == *"__HARMONY_RANK__"* ]]; then
    for _ in 1 2 3 4 5 6 7 8; do echo "__HARMONY_RANK__"; done
    exit 0
fi
"$@"
""",
        )
        self._write_exec(
            os.path.join(self.mock_bin_dir, "mpiexec"),
            f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "--version" ]]; then
    echo "mpiexec (OpenRTE) Open MPI 5.0.5"
    exit 0
fi
echo "mpiexec $*" >> "{self.call_log}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -x|--hostfile|-np|--prefix) shift 2 ;;
        --) shift; break ;;
        *) break ;;
    esac
done
"$@"
""",
        )
        env = self.env.copy()
        env["BENCH_NPS"] = "2 4"
        proc = subprocess.run(
            ["bash", os.path.join(self.scripts_pbs_dir, "run_benchmark_job.sh"), "balance_modes"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        out_root = os.path.join(self.work_dir, "results", "benchmark_run_balance_modes_999.frontend")
        self.assertTrue(os.path.isfile(os.path.join(out_root, "topo_metrics_cluster.json")))
        self.assertTrue(os.path.isfile(os.path.join(out_root, "topo_metrics_cluster_compute-1-0.json")))
        with open(self.call_log, encoding="utf-8") as fh:
            calls = fh.read()
        self.assertIn("mpiexec -x LD_LIBRARY_PATH --hostfile", calls)
        self.assertIn("-np 2", calls)
        self.assertIn("-np 4", calls)
        self.assertIn("--stats-interval 1000", calls)

    def test_default_execution_parameters_match_standard_runner(self):
        self._write_exec(
            os.path.join(self.mock_bin_dir, "prun"),
            f"""#!/usr/bin/env bash
if [[ "$*" == *"__HARMONY_RANK__"* ]]; then
    n=$(wc -l < "$PBS_NODEFILE")
    for ((i=0; i<n; i++)); do echo "__HARMONY_RANK__"; done
    exit 0
fi
"$@"
""",
        )
        env = self.env.copy()
        env.pop("BENCH_ITERATIONS", None)
        env.pop("BENCH_REPETITIONS", None)
        env.pop("BENCH_POLICIES", None)
        env["BENCH_NPS"] = "2"
        env["BENCH_BENCHMARKS"] = "kneighbor"
        env["BENCH_ALGOS"] = "erad"
        proc = subprocess.run(
            ["bash", os.path.join(self.scripts_pbs_dir, "run_benchmark_job.sh"), "erad_hwtopolb"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        with open(self.call_log, encoding="utf-8") as fh:
            calls = fh.read()
        self.assertIn("--n 1000000", calls)
        self.assertIn("--n 2000000", calls)
        self.assertIn("--iterations 100", calls)

        out_root = os.path.join(self.work_dir, "results", "benchmark_run_erad_hwtopolb_999.frontend")
        med_manifest = os.path.join(out_root, "np-2", "medium", "run_manifest.json")
        large_manifest = os.path.join(out_root, "np-2", "large", "run_manifest.json")
        self.assertTrue(os.path.isfile(med_manifest))
        self.assertTrue(os.path.isfile(large_manifest))
        with open(med_manifest, encoding="utf-8") as fh:
            med_data = json.load(fh)
        with open(large_manifest, encoding="utf-8") as fh:
            large_data = json.load(fh)
        self.assertEqual(med_data["parameters"]["repetitions"], 3)
        self.assertEqual(large_data["parameters"]["repetitions"], 2)
        self.assertEqual(med_data["parameters"]["scale"], "medium")
        self.assertEqual(large_data["parameters"]["scale"], "large")
        med_matrix = [r for r in med_data["runs"] if r["stage"] == "matrix" and r["algo"] == "erad"]
        large_matrix = [r for r in large_data["runs"] if r["stage"] == "matrix" and r["algo"] == "erad"]
        self.assertEqual(len(med_matrix), 3)
        self.assertEqual(len(large_matrix), 2)
        self.assertLess(calls.index("--n 1000000"), calls.index("--n 2000000"))

    def test_np2_only_skips_compute_1_0_preflight_pair(self):
        self._write_exec(
            os.path.join(self.mock_bin_dir, "prun"),
            f"""#!/usr/bin/env bash
if [[ "$*" == *"__HARMONY_RANK__"* ]]; then
    n=$(wc -l < "$PBS_NODEFILE")
    for ((i=0; i<n; i++)); do echo "__HARMONY_RANK__"; done
    exit 0
fi
echo "prun np=$(wc -l < "$PBS_NODEFILE") $*" >> "{self.call_log}"
"$@"
""",
        )
        env = self.env.copy()
        env["BENCH_NPS"] = "2"
        proc = subprocess.run(
            ["bash", os.path.join(self.scripts_pbs_dir, "run_benchmark_job.sh"), "balance_modes"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        out_root = os.path.join(self.work_dir, "results", "benchmark_run_balance_modes_999.frontend")
        self.assertTrue(os.path.isfile(os.path.join(out_root, "topo_metrics_cluster.json")))
        self.assertFalse(os.path.exists(os.path.join(out_root, "topo_metrics_cluster_compute-1-0.json")))


if __name__ == "__main__":
    unittest.main()
