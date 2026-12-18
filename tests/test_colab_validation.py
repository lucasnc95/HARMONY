"""Unit tests for colab/run_validation.sh Pre-Cluster Validation runner."""

import json
import os
import stat
import subprocess
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VALIDATION_SCRIPT = os.path.join(REPO_ROOT, "colab", "run_validation.sh")

REQUIRED_BENCH_BINARIES = [
    "topo_probe",
    "migration_profiler",
    "kneighbor",
    "leanmd",
]
REQUIRED_TEST_BINARIES = [
    "test_topo_metrics",
    "test_algorithms",
    "test_numa_cost",
    "test_contention_power",
    "test_hierarchical",
    "test_0_elements",
    "test_benchmarks",
    "test_hierarchical_1gpu",
    "test_runtime_simulated",
    "test_probe_runtime_integration",
    "test_async_halo_opencl",
]


class TestColabValidation(unittest.TestCase):
    """Test suite for colab/run_validation.sh validation runner."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.mock_bin = os.path.join(self.temp_dir.name, "mock_bin")
        self.fake_bin_dir = os.path.join(self.temp_dir.name, "bin")
        self.fake_test_bin_dir = os.path.join(self.temp_dir.name, "tests_bin")
        self.runs_dir = os.path.join(self.temp_dir.name, "runs")
        self.invocations_log = os.path.join(self.temp_dir.name, "invocations.jsonl")
        os.makedirs(self.mock_bin, exist_ok=True)
        os.makedirs(self.fake_bin_dir, exist_ok=True)
        os.makedirs(self.fake_test_bin_dir, exist_ok=True)
        os.makedirs(self.runs_dir, exist_ok=True)

        for b in REQUIRED_BENCH_BINARIES:
            path = os.path.join(self.fake_bin_dir, b)
            with open(path, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(path, 0o755)
        for tb in REQUIRED_TEST_BINARIES:
            path = os.path.join(self.fake_test_bin_dir, tb)
            with open(path, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(path, 0o755)

        self._create_mock_mpirun()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_mock_mpirun(
        self,
        fail_target=None,
        fail_code=1,
        non_finite_bench=None,
        halo_np1_code=0,
        halo_np2_code=0,
        csv_defect=None,
        probe_defect=None,
        migration_defect=None,
    ):
        """Creates a mock mpirun script that logs all invocations and simulates behaviors.

        csv_defect: optional '<bench>:<algo>:<output|report>:<missing|empty>' specifier.
        probe_defect: optional '<np1|np2|measured>:<missing|empty|synthetic|fail>' specifier for topo_probe JSON output.
        migration_defect: optional '<missing|empty|fail>' specifier for migration_profiler output.
        """
        path = os.path.join(self.mock_bin, "mpirun")
        script = f"""#!/usr/bin/env bash
set -e

if [[ -n "${{INVOCATIONS_LOG:-}}" ]]; then
    python3 -c '
import json, sys, os
log_file = os.environ["INVOCATIONS_LOG"]
record = {{
    "args": sys.argv[1:],
    "ompi_root": os.environ.get("OMPI_ALLOW_RUN_AS_ROOT", ""),
    "ompi_confirm": os.environ.get("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", ""),
}}
with open(log_file, "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\\n")
' "$@"
fi

cmd_args="$*"

if [[ -n "{fail_target or ''}" && "$cmd_args" == *"{fail_target or ''}"* ]]; then
    echo "Simulated target failure for {fail_target}" >&2
    exit {fail_code}
fi

if [[ -n "{non_finite_bench or ''}" && "$cmd_args" == *"{non_finite_bench or ''}"* ]]; then
    echo "Stencil verification failed at index 42: actual=nan reference=1.0000" >&2
    exit 1
fi

if [[ "$cmd_args" == *"test_async_halo_opencl"* ]]; then
    if [[ "$cmd_args" == *"-np 1"* ]]; then
        if [[ {halo_np1_code} -eq 77 ]]; then
            echo "SKIP: asynchronous OpenCL halo test needs >= 1 OpenCL GPU per MPI rank"
            exit 77
        elif [[ {halo_np1_code} -ne 0 ]]; then
            echo "Preflight failed: requires >= 1 verified OpenCL GPU per MPI rank" >&2
            exit {halo_np1_code}
        fi
        echo "PASS: asynchronous OpenCL halo matches two-step CPU reference"
        exit 0
    fi
    if [[ "$cmd_args" == *"-np 2"* ]]; then
        if [[ {halo_np2_code} -eq 77 ]]; then
            echo "SKIP: asynchronous OpenCL halo test needs >= 1 OpenCL GPU per MPI rank"
            exit 77
        elif [[ {halo_np2_code} -ne 0 ]]; then
            echo "Preflight failed: requires >= 1 verified OpenCL GPU per MPI rank" >&2
            exit {halo_np2_code}
        fi
        echo "PASS: asynchronous OpenCL halo matches two-step CPU reference"
        exit 0
    fi
fi

if [[ "$cmd_args" == *"test_probe_runtime_integration"* ]]; then
    probe_arg="${{@: -1}}"
    if [[ ! -s "$probe_arg" ]]; then
        echo "ERROR: Missing or empty probe JSON: $probe_arg" >&2
        exit 1
    fi
    echo "Probe JSON loaded from $probe_arg"
    exit 0
fi

if [[ "$cmd_args" == *"topo_probe"* ]]; then
    out_json=""
    np_val=""
    is_synthetic=0
    args=("$@")
    for ((i=0; i<${{#args[@]}}; i++)); do
        case "${{args[$i]}}" in
            --output-json) out_json="${{args[$((i+1))]}}" ;;
            -np) np_val="${{args[$((i+1))]}}" ;;
            --synthetic) is_synthetic=1 ;;
        esac
    done
    pdefect="{probe_defect or ''}"
    if [[ "$is_synthetic" -eq 0 ]]; then
        if [[ "$pdefect" == "measured:fail" ]]; then
            echo "ERROR: OpenCL GPU discovery failed in measured mode" >&2
            exit 1
        elif [[ "$pdefect" == "measured:missing" ]]; then
            :
        elif [[ "$pdefect" == "measured:empty" ]]; then
            : > "$out_json"
        elif [[ "$pdefect" == "measured:synthetic" ]]; then
            printf '{{"synthetic": true, "pcie_latency_ns": [1000.0]}}\n' > "$out_json"
        elif [[ -n "$out_json" ]]; then
            printf '{{"pcie_latency_ns": [1200.0, 1250.0], "pcie_bandwidth_gbps": [12.5, 12.4], "mpi_latency_ns": [0.0, 450.0, 450.0, 0.0], "mpi_bandwidth_gbps": [0.0, 8.2, 8.2, 0.0], "synthetic": false}}\n' > "$out_json"
        fi
        echo "mode=measured"
        exit 0
    fi
    if [[ -n "$out_json" ]]; then
        if [[ "$pdefect" == "np${{np_val}}:missing" ]]; then
            :
        elif [[ "$pdefect" == "np${{np_val}}:empty" ]]; then
            : > "$out_json"
        else
            printf '{{"synthetic": true, "mpi_ranks": %s, "pcie_latency_ns": [1000.0]}}\n' "${{np_val:-1}}" > "$out_json"
        fi
    fi
    echo "mode=synthetic"
    exit 0
fi

if [[ "$cmd_args" == *"migration_profiler"* ]]; then
    profile_out="${{@: -1}}"
    mdefect="{migration_defect or ''}"
    if [[ "$mdefect" == "fail" ]]; then
        echo "ERROR: migration_profiler OpenCL device probe failed" >&2
        exit 1
    elif [[ "$mdefect" == "missing" ]]; then
        :
    elif [[ "$mdefect" == "empty" ]]; then
        : > "$profile_out"
    else
        printf "Max_Volume_Bytes\\tm_TempoPorByte\\tb_Latencia\\n" > "$profile_out"
        printf "4096\\t1.5e-09\\t2.0e-05\\n" >> "$profile_out"
        printf "1048576\\t8.0e-10\\t2.5e-05\\n" >> "$profile_out"
    fi
    echo "Profiling completed. Linear segments saved to $profile_out"
    exit 0
fi

if [[ "$cmd_args" == *"kneighbor"* || "$cmd_args" == *"leanmd"* ]]; then
    bench_name="kneighbor"
    [[ "$cmd_args" == *"leanmd"* ]] && bench_name="leanmd"
    algo=""
    out_csv=""
    rep_csv=""
    args=("$@")
    for ((i=0; i<${{#args[@]}}; i++)); do
        case "${{args[$i]}}" in
            --balance-algo) algo="${{args[$((i+1))]}}" ;;
            --output-csv) out_csv="${{args[$((i+1))]}}" ;;
            --report-csv) rep_csv="${{args[$((i+1))]}}" ;;
        esac
    done

    defect="{csv_defect or ''}"
    if [[ -n "$out_csv" ]]; then
        if [[ "$defect" == "${{bench_name}}:${{algo}}:output:missing" ]]; then
            :
        elif [[ "$defect" == "${{bench_name}}:${{algo}}:output:empty" ]]; then
            : > "$out_csv"
        else
            echo "step,elapsed_s" > "$out_csv"
            echo "0,0.01" >> "$out_csv"
        fi
    fi
    if [[ -n "$rep_csv" ]]; then
        if [[ "$defect" == "${{bench_name}}:${{algo}}:report:missing" ]]; then
            :
        elif [[ "$defect" == "${{bench_name}}:${{algo}}:report:empty" ]]; then
            : > "$rep_csv"
        else
            echo "bench,algo,total_time_s" > "$rep_csv"
            echo "${{bench_name}},${{algo}},1.234" >> "$rep_csv"
        fi
    fi
    echo "[${{bench_name}}] algo=${{algo}} mode=gpu_opencl total_time_s=1.234 loop_time_s=0.987 num_rebalances=4"
    exit 0
fi

exit 0
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IEXEC)
        return path

    def _run_validation(self, args=None, extra_env=None):
        cmd = ["bash", VALIDATION_SCRIPT]
        if args:
            cmd.extend(args)

        env = os.environ.copy()
        env["PATH"] = f"{self.mock_bin}:{env['PATH']}"
        env["INVOCATIONS_LOG"] = self.invocations_log
        env["BIN_DIR"] = self.fake_bin_dir
        env["TEST_BIN_DIR"] = self.fake_test_bin_dir
        env["RUNS_DIR"] = self.runs_dir
        if extra_env:
            env.update(extra_env)

        return subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )

    def _get_invocations(self):
        if not os.path.exists(self.invocations_log):
            return []
        with open(self.invocations_log, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def test_file_exists_and_shebang(self):
        """colab/run_validation.sh must exist and declare a bash shebang."""
        self.assertTrue(os.path.isfile(VALIDATION_SCRIPT), f"Missing {VALIDATION_SCRIPT}")
        with open(VALIDATION_SCRIPT, "r", encoding="utf-8") as f:
            self.assertEqual(f.readline().strip(), "#!/usr/bin/env bash")

    def test_bash_syntax_valid(self):
        """colab/run_validation.sh must pass bash -n syntax validation."""
        result = subprocess.run(
            ["bash", "-n", VALIDATION_SCRIPT],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"Syntax error: {result.stderr}")

    def test_dry_run_flag(self):
        """--dry-run should print planned phases without invoking mpirun."""
        res = self._run_validation(args=["--dry-run"])
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        combined = res.stdout + res.stderr
        self.assertIn("[DRY-RUN]", combined)
        self.assertIn("Phase 1", combined)
        self.assertIn("Phase 2", combined)
        self.assertIn("--require-gpu", combined)
        self.assertIn("Phase 3", combined)
        self.assertEqual(len(self._get_invocations()), 0, "No mpirun calls expected in dry run")

    def test_dry_run_env_var(self):
        """COLAB_VALIDATION_DRY_RUN=1 should trigger dry run mode."""
        res = self._run_validation(extra_env={"COLAB_VALIDATION_DRY_RUN": "1"})
        self.assertEqual(res.returncode, 0, f"Dry-run env failed: {res.stderr}\n{res.stdout}")
        self.assertIn("[DRY-RUN]", res.stdout + res.stderr)
        self.assertEqual(len(self._get_invocations()), 0)

    def test_openmpi_root_execution_flags(self):
        """Must set OMPI_ALLOW_RUN_AS_ROOT=1 and OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()
        self.assertGreater(len(invocations), 0, "Expected mpirun invocations")
        for inv in invocations:
            self.assertEqual(inv["ompi_root"], "1")
            self.assertEqual(inv["ompi_confirm"], "1")
            args_str = " ".join(inv["args"])
            self.assertIn("--allow-run-as-root", args_str, f"--allow-run-as-root missing in {args_str}")

    def test_phase1_unit_tests_invocations(self):
        """Phase 1 must execute core R1-R5 unit tests from TEST_BIN_DIR."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()

        for test_name in ("test_topo_metrics", "test_algorithms", "test_numa_cost", "test_contention_power", "test_hierarchical"):
            calls = [inv for inv in invocations if any(os.path.basename(a) == test_name for a in inv["args"])]
            self.assertEqual(len(calls), 1, f"{test_name} must be called once")
            args = calls[0]["args"]
            self.assertIn("-np", args)
            expected_np = "2" if test_name == "test_hierarchical" else "1"
            self.assertEqual(args[args.index("-np") + 1], expected_np)

    def test_phase2_halo_integration_np1_and_np2(self):
        """Phase 2 must execute test_async_halo_opencl with --require-gpu for -np 1 and -np 2."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()

        halo_calls = [inv for inv in invocations if any("test_async_halo_opencl" in a for a in inv["args"])]
        self.assertEqual(len(halo_calls), 2, "test_async_halo_opencl must be called twice (np 1 and np 2)")

        np1_call = [c for c in halo_calls if "-np" in c["args"] and c["args"][c["args"].index("-np") + 1] == "1"]
        self.assertEqual(len(np1_call), 1)
        self.assertIn("--require-gpu", np1_call[0]["args"])

        np2_call = [c for c in halo_calls if "-np" in c["args"] and c["args"][c["args"].index("-np") + 1] == "2"]
        self.assertEqual(len(np2_call), 1)
        self.assertIn("--oversubscribe", np2_call[0]["args"])
        self.assertIn("--require-gpu", np2_call[0]["args"])

    def _assert_phase2_fails(self, halo_np1_code=0, halo_np2_code=0, expected_np1="PASS", expected_np2="PENDING"):
        self._create_mock_mpirun(halo_np1_code=halo_np1_code, halo_np2_code=halo_np2_code)
        res = self._run_validation()
        self.assertNotEqual(res.returncode, 0, f"Expected non-zero exit when halo fails: {res.stdout}\n{res.stderr}")

        status_path = os.path.join(self.runs_dir, "colab_status.json")
        self.assertTrue(os.path.exists(status_path))
        with open(status_path, "r", encoding="utf-8") as f:
            status_data = json.load(f)

        self.assertEqual(status_data["status"], "FAIL")
        phase2 = status_data["phases"]["phase2_halo_integration"]
        self.assertEqual(phase2["status"], "FAIL")
        self.assertEqual(phase2["test_async_halo_opencl_np1"], expected_np1)
        self.assertEqual(phase2["test_async_halo_opencl_np2"], expected_np2)

    def test_phase2_rejects_skip_code_77(self):
        """Exit code 77 (SKIP) from 1-rank or 2-rank halo test must fail Phase 2 and overall status."""
        with self.subTest(ranks=1):
            self._assert_phase2_fails(halo_np1_code=77, expected_np1="FAIL", expected_np2="PENDING")
        with self.subTest(ranks=2):
            self._assert_phase2_fails(halo_np2_code=77, expected_np1="PASS", expected_np2="FAIL")

    def test_phase2_rejects_nonzero_gpu_failure(self):
        """Non-zero exit code from halo --require-gpu must fail Phase 2 and overall status."""
        with self.subTest(ranks=1):
            self._assert_phase2_fails(halo_np1_code=1, expected_np1="FAIL", expected_np2="PENDING")
        with self.subTest(ranks=2):
            self._assert_phase2_fails(halo_np2_code=1, expected_np1="PASS", expected_np2="FAIL")

    def test_phase3_fast_benchmarks_matrix_and_flags(self):
        """Phase 3 must execute kneighbor and leanmd using refactored harmony CLI flags."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()

        bench_calls = [
            inv for inv in invocations
            if any(os.path.basename(a) in ("kneighbor", "leanmd") for a in inv["args"])
        ]
        self.assertEqual(len(bench_calls), 4, f"Expected 4 benchmark invocations, got {len(bench_calls)}")

        for call in bench_calls:
            args = call["args"]
            self.assertIn("-np", args)
            self.assertEqual(args[args.index("-np") + 1], "2")
            self.assertIn("--oversubscribe", args)
            self.assertEqual(args[args.index("--n") + 1], "50000")
            self.assertEqual(args[args.index("--iterations") + 1], "20")
            self.assertEqual(args[args.index("--balance-interval") + 1], "5")
            self.assertIn("--balance-algo", args)
            self.assertIn("--output-csv", args)
            self.assertIn("--report-csv", args)
            self.assertNotIn("--steps", args)
            self.assertNotIn("--algo", args)

        for bench in ("kneighbor", "leanmd"):
            for algo in ("erad", "hwtopolb"):
                matching = [
                    c for c in bench_calls
                    if any(os.path.basename(a) == bench for a in c["args"])
                    and c["args"][c["args"].index("--balance-algo") + 1] == algo
                ]
                self.assertEqual(len(matching), 1, f"Missing run for {bench} with {algo}")

    def test_phase3_configurable_benchmark_dimensions(self):
        """Should respect BENCH_STEPS, BENCH_INTERVAL, and BENCH_N overrides."""
        res = self._run_validation(
            extra_env={
                "BENCH_STEPS": "35",
                "BENCH_INTERVAL": "7",
                "BENCH_N": "120000",
            }
        )
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()
        bench_calls = [
            inv for inv in invocations
            if any(os.path.basename(a) in ("kneighbor", "leanmd") for a in inv["args"])
        ]
        for call in bench_calls:
            args = call["args"]
            self.assertEqual(args[args.index("--n") + 1], "120000")
            self.assertEqual(args[args.index("--iterations") + 1], "35")
            self.assertEqual(args[args.index("--balance-interval") + 1], "7")

    def test_status_json_and_log_artifacts_emitted(self):
        """Logs and colab_status.json must be emitted in RUNS_DIR."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")

        status_path = os.path.join(self.runs_dir, "colab_status.json")
        self.assertTrue(os.path.exists(status_path))

        with open(status_path, "r", encoding="utf-8") as f:
            status_data = json.load(f)

        self.assertEqual(status_data["status"], "PASS")
        self.assertIn("phases", status_data)
        self.assertIn("phase1_unit_tests", status_data["phases"])
        self.assertIn("phase2_halo_integration", status_data["phases"])
        self.assertIn("phase3_fast_benchmarks", status_data["phases"])

        for log_name in (
            "test_topo_metrics.log",
            "test_algorithms.log",
            "test_numa_cost.log",
            "test_contention_power.log",
            "test_hierarchical.log",
            "test_async_halo_opencl_np1.log",
            "test_async_halo_opencl_np2.log",
            "kneighbor_erad.log",
            "kneighbor_hwtopolb.log",
            "leanmd_erad.log",
            "leanmd_hwtopolb.log",
        ):
            self.assertTrue(
                os.path.exists(os.path.join(self.runs_dir, log_name)),
                f"Missing log artifact {log_name} in {self.runs_dir}",
            )

        for bench in ("kneighbor", "leanmd"):
            for algo in ("erad", "hwtopolb"):
                for suffix in (".csv", "_report.csv"):
                    csv_path = os.path.join(self.runs_dir, f"{bench}_{algo}{suffix}")
                    self.assertTrue(os.path.exists(csv_path), f"Missing CSV artifact {csv_path}")
                    self.assertGreater(os.path.getsize(csv_path), 0, f"Empty CSV artifact {csv_path}")

    def test_phase3_rejects_missing_or_empty_csv_artifacts(self):
        """Phase 3 must fail if --output-csv or --report-csv is missing or empty."""
        cases = [
            ("kneighbor", "erad", "output", "missing"),
            ("kneighbor", "erad", "report", "empty"),
            ("kneighbor", "hwtopolb", "output", "empty"),
            ("kneighbor", "hwtopolb", "report", "missing"),
            ("leanmd", "erad", "output", "missing"),
            ("leanmd", "erad", "report", "empty"),
            ("leanmd", "hwtopolb", "output", "empty"),
            ("leanmd", "hwtopolb", "report", "missing"),
        ]
        for bench, algo, kind, mode in cases:
            with self.subTest(bench=bench, algo=algo, kind=kind, mode=mode):
                # Clean RUNS_DIR between subtests so stale CSVs from prior subtests cannot mask missing files
                for entry in os.listdir(self.runs_dir):
                    os.remove(os.path.join(self.runs_dir, entry))
                self._create_mock_mpirun(csv_defect=f"{bench}:{algo}:{kind}:{mode}")
                res = self._run_validation()
                self.assertNotEqual(
                    res.returncode,
                    0,
                    f"Expected failure when {bench} ({algo}) {kind} CSV is {mode}",
                )
                status_path = os.path.join(self.runs_dir, "colab_status.json")
                self.assertTrue(os.path.exists(status_path))
                with open(status_path, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                self.assertEqual(status_data["status"], "FAIL")
                phase3 = status_data["phases"]["phase3_fast_benchmarks"]
                self.assertEqual(phase3["status"], "FAIL")
                self.assertEqual(phase3[f"{bench}_{algo}"], "FAIL")

    def test_fails_on_unit_test_failure(self):
        """Should fail with non-zero exit code if Phase 1 unit test fails."""
        self._create_mock_mpirun(fail_target="test_algorithms", fail_code=1)
        res = self._run_validation()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Simulated target failure for test_algorithms", res.stderr + res.stdout)

        status_path = os.path.join(self.runs_dir, "colab_status.json")
        self.assertTrue(os.path.exists(status_path))
        with open(status_path, "r", encoding="utf-8") as f:
            status_data = json.load(f)
        self.assertEqual(status_data["status"], "FAIL")

    def test_fails_on_non_finite_rejection(self):
        """Should fail with non-zero exit code if benchmark detects non-finite output."""
        self._create_mock_mpirun(non_finite_bench="kneighbor")
        res = self._run_validation()
        self.assertNotEqual(res.returncode, 0)
        combined = res.stderr + res.stdout
        self.assertTrue("Stencil verification failed" in combined or "verification failed" in combined)

        status_path = os.path.join(self.runs_dir, "colab_status.json")
        self.assertTrue(os.path.exists(status_path))
        with open(status_path, "r", encoding="utf-8") as f:
            status_data = json.load(f)
        self.assertEqual(status_data["status"], "FAIL")

    def test_fails_on_missing_binaries(self):
        """Should fail with clear error message if required binaries are missing."""
        empty_bin_dir = os.path.join(self.temp_dir.name, "empty_bin")
        empty_test_bin_dir = os.path.join(self.temp_dir.name, "empty_test_bin")
        os.makedirs(empty_bin_dir, exist_ok=True)
        os.makedirs(empty_test_bin_dir, exist_ok=True)
        res = self._run_validation(
            extra_env={"BIN_DIR": empty_bin_dir, "TEST_BIN_DIR": empty_test_bin_dir}
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Missing required binary", res.stderr + res.stdout)

    def _create_mock_nvidia_smi(
        self,
        throttle_reason="0x0000000000000000",
        gpu_name="Tesla T4",
        temp="58",
        util="74",
        gfx_clk="1590",
        mem_clk="5001",
        power="48.5",
        pid_log_file=None,
    ):
        """Creates a mock nvidia-smi in self.mock_bin for telemetry probe tests."""
        path = os.path.join(self.mock_bin, "nvidia-smi")
        pid_snippet = ""
        if pid_log_file:
            pid_snippet = f'echo "$$" >> "{pid_log_file}"\n'
        script = f"""#!/usr/bin/env bash
set -e
{pid_snippet}if [[ "$*" == *"--query-gpu="* ]]; then
    echo "2026/12/18 09:30:00.000, {gpu_name}, {temp}, {util}, {gfx_clk}, {mem_clk}, {power}, {throttle_reason}"
    exit 0
fi
if [[ "$*" == *"--query-compute-apps="* ]]; then
    exit 0
fi
exit 0
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IEXEC)
        return path

    def test_phase3_background_telemetry_sampling_and_idle_no_warning(self):
        """Phase 3 must sample telemetry via telemetry_probe.sh into hardware_telemetry.log without false-positive throttling on idle."""
        for reason in ("0x0000000000000000", "0x0000000000000001", "GpuIdle", "None"):
            with self.subTest(throttle_reason=reason):
                for entry in os.listdir(self.runs_dir):
                    os.remove(os.path.join(self.runs_dir, entry))
                self._create_mock_nvidia_smi(throttle_reason=reason)
                res = self._run_validation(extra_env={"TELEMETRY_INTERVAL_S": "0.1"})
                self.assertEqual(res.returncode, 0, f"Validation failed: {res.stderr}\n{res.stdout}")

                telem_log = os.path.join(self.runs_dir, "hardware_telemetry.log")
                self.assertTrue(os.path.exists(telem_log), "hardware_telemetry.log must be created in RUNS_DIR")
                with open(telem_log, "r", encoding="utf-8") as f:
                    telem_text = f.read()
                self.assertIn("Tesla T4", telem_text)
                self.assertIn(reason, telem_text)

                status_path = os.path.join(self.runs_dir, "colab_status.json")
                with open(status_path, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                self.assertEqual(status_data["status"], "PASS")
                self.assertIn("telemetry", status_data)
                telem = status_data["telemetry"]
                self.assertEqual(telem["log_file"], telem_log)
                self.assertGreaterEqual(telem["sample_count"], 1)
                self.assertFalse(telem["throttling_detected"])
                self.assertEqual(telem["throttle_reasons"], [])
                self.assertIsNone(telem["warning"])

    def _is_pid_alive(self, pid):
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def test_phase3_telemetry_cleanup_on_failure_and_err_trap(self):
        """Background telemetry sampler and child processes must be terminated cleanly on failure and ERR trap."""
        for mode in ("bench_fail", "err_trap"):
            with self.subTest(mode=mode):
                for entry in os.listdir(self.runs_dir):
                    full = os.path.join(self.runs_dir, entry)
                    if os.path.isdir(full):
                        os.rmdir(full)
                    else:
                        os.remove(full)

                pid_file = os.path.join(self.temp_dir.name, f"pids_{mode}.txt")
                ready_file = os.path.join(self.temp_dir.name, f"probe_ready_{mode}.flag")
                for p in (pid_file, ready_file):
                    if os.path.exists(p):
                        os.remove(p)

                # Mock nvidia-smi that logs sampler/probe/sleep PIDs and stays busy briefly
                smi_path = os.path.join(self.mock_bin, "nvidia-smi")
                with open(smi_path, "w", encoding="utf-8") as f:
                    f.write(
                        f"""#!/usr/bin/env bash
probe_pid="$PPID"
sampler_pid="$(ps -o ppid= -p "$probe_pid" 2>/dev/null | tr -d '[:space:]')"
echo "$$" >> "{pid_file}"
echo "$probe_pid" >> "{pid_file}"
[[ -n "$sampler_pid" ]] && echo "$sampler_pid" >> "{pid_file}"
if [[ "$*" == *"--query-gpu="* ]]; then
    echo "2026/12/18 09:30:00.000, Tesla T4, 58, 74, 1590, 5001, 48.5, 0x0000000000000000"
    sleep 15 &
    child_sleep=$!
    echo "$child_sleep" >> "{pid_file}"
    : > "{ready_file}"
    wait "$child_sleep"
    exit 0
fi
exit 0
"""
                    )
                os.chmod(smi_path, 0o755)

                if mode == "bench_fail":
                    self._create_mock_mpirun(fail_target="leanmd", fail_code=1)
                else:
                    self._create_mock_mpirun()
                    # Creating a directory where rm -f expects a CSV triggers ERR trap during Phase 3
                    os.makedirs(os.path.join(self.runs_dir, "leanmd_erad.csv"), exist_ok=True)

                # Wrap mock mpirun so kneighbor waits until the telemetry probe is actively running
                mpirun_path = os.path.join(self.mock_bin, "mpirun")
                mpirun_inner = os.path.join(self.mock_bin, "mpirun_inner")
                os.replace(mpirun_path, mpirun_inner)
                with open(mpirun_path, "w", encoding="utf-8") as f:
                    f.write(
                        f"""#!/usr/bin/env bash
if [[ "$*" == *"kneighbor"* ]]; then
    for _ in $(seq 1 150); do
        [[ -f "{ready_file}" ]] && break
        sleep 0.02
    done
fi
exec "{mpirun_inner}" "$@"
"""
                    )
                os.chmod(mpirun_path, 0o755)

                env = os.environ.copy()
                env["PATH"] = f"{self.mock_bin}:{env['PATH']}"
                env["INVOCATIONS_LOG"] = self.invocations_log
                env["BIN_DIR"] = self.fake_bin_dir
                env["TEST_BIN_DIR"] = self.fake_test_bin_dir
                env["RUNS_DIR"] = self.runs_dir
                env["TELEMETRY_INTERVAL_S"] = "30"

                res = subprocess.run(
                    ["bash", VALIDATION_SCRIPT],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=8,
                )
                self.assertNotEqual(res.returncode, 0)

                status_path = os.path.join(self.runs_dir, "colab_status.json")
                self.assertTrue(os.path.exists(status_path))
                with open(status_path, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                self.assertEqual(status_data["status"], "FAIL")

                self.assertTrue(os.path.exists(pid_file), "Telemetry probe must have started")
                with open(pid_file, "r", encoding="utf-8") as f:
                    pids = sorted({int(line.strip()) for line in f if line.strip()})
                self.assertGreater(len(pids), 0)
                for pid in pids:
                    self.assertFalse(
                        self._is_pid_alive(pid),
                        f"Orphaned telemetry process PID {pid} still alive after {mode}",
                    )

    def test_phase3_throttling_detection_and_reporting(self):
        """Active non-idle clocks_throttle_reasons.active must set warning in colab_status.json and summary."""
        cases = [
            ("0x0000000000000004", "0x0000000000000004"),
            ("0x0000000000000021", "0x0000000000000021"),
            ("SwPowerCap", "SwPowerCap"),
            ("GpuIdle, HwThermalSlowdown", "HwThermalSlowdown"),
        ]
        for smi_reason, expected_reason in cases:
            with self.subTest(smi_reason=smi_reason):
                for entry in os.listdir(self.runs_dir):
                    os.remove(os.path.join(self.runs_dir, entry))
                self._create_mock_nvidia_smi(throttle_reason=smi_reason)
                res = self._run_validation(extra_env={"TELEMETRY_INTERVAL_S": "0.1"})
                self.assertEqual(res.returncode, 0, f"Validation failed: {res.stderr}\n{res.stdout}")

                status_path = os.path.join(self.runs_dir, "colab_status.json")
                with open(status_path, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                self.assertEqual(status_data["status"], "PASS")
                telem = status_data["telemetry"]
                self.assertTrue(telem["throttling_detected"])
                self.assertIn(expected_reason, telem["throttle_reasons"])
                self.assertNotIn("GpuIdle", telem["throttle_reasons"])
                self.assertIsNotNone(telem["warning"])
                self.assertIn(expected_reason, telem["warning"])

                combined = res.stdout + res.stderr
                self.assertIn("WARNING", combined)
                self.assertIn(expected_reason, combined)

    def test_phase3_telemetry_unavailable_fallback_no_false_positive(self):
        """Placeholder lines when nvidia-smi is unavailable must not trigger false throttling warnings."""
        no_smi_probe = os.path.join(self.temp_dir.name, "probe_no_smi.sh")
        with open(no_smi_probe, "w", encoding="utf-8") as f:
            f.write(
                """#!/usr/bin/env bash
echo "localhost, 0, 2026-12-18 09:30:00, placeholder, N/A, N/A, N/A, N/A, N/A, [N/A] (nvidia-smi not available)"
echo "# [compute-apps] host=localhost rank=0 shared_workload=none"
"""
            )
        os.chmod(no_smi_probe, 0o755)
        res = self._run_validation(
            extra_env={
                "TELEMETRY_PROBE_SCRIPT": no_smi_probe,
                "TELEMETRY_INTERVAL_S": "0.1",
            }
        )
        self.assertEqual(res.returncode, 0, f"Validation failed: {res.stderr}\n{res.stdout}")
        status_path = os.path.join(self.runs_dir, "colab_status.json")
        with open(status_path, "r", encoding="utf-8") as f:
            status_data = json.load(f)
        telem = status_data["telemetry"]
        self.assertEqual(telem["sample_count"], 0)
        self.assertFalse(telem["throttling_detected"])
        self.assertEqual(telem["throttle_reasons"], [])
        self.assertIsNone(telem["warning"])

    def test_dry_run_mentions_telemetry_without_invoking_nvidia_smi(self):
        """--dry-run must report Phase 3 telemetry plan without executing nvidia-smi or writing telemetry log."""
        pid_file = os.path.join(self.temp_dir.name, "dry_run_smi.txt")
        self._create_mock_nvidia_smi(pid_log_file=pid_file)
        res = self._run_validation(args=["--dry-run"])
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        self.assertIn("hardware_telemetry.log", res.stdout + res.stderr)
        self.assertFalse(os.path.exists(pid_file))
        self.assertFalse(os.path.exists(os.path.join(self.runs_dir, "hardware_telemetry.log")))

    def test_dry_run_includes_expanded_unit_tests(self):
        """--dry-run output must include the expanded Phase 1 C++ test binaries."""
        res = self._run_validation(args=["--dry-run"])
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        combined = res.stdout + res.stderr
        for test_name in (
            "test_0_elements",
            "test_benchmarks",
            "test_hierarchical_1gpu",
            "test_runtime_simulated",
        ):
            self.assertIn(test_name, combined)

    def test_phase1_expanded_unit_tests_invocations_and_status(self):
        """Phase 1 must execute test_0_elements, test_benchmarks, test_hierarchical_1gpu, and test_runtime_simulated."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()

        with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
            status_data = json.load(f)
        phase1 = status_data["phases"]["phase1_unit_tests"]

        for test_name in (
            "test_0_elements",
            "test_benchmarks",
            "test_hierarchical_1gpu",
            "test_runtime_simulated",
        ):
            calls = [inv for inv in invocations if any(os.path.basename(a) == test_name for a in inv["args"])]
            self.assertEqual(len(calls), 1, f"{test_name} must be called once")
            args = calls[0]["args"]
            self.assertIn("-np", args)
            self.assertEqual(args[args.index("-np") + 1], "1")
            self.assertTrue(
                os.path.exists(os.path.join(self.runs_dir, f"{test_name}.log")),
                f"Missing log artifact {test_name}.log",
            )
            self.assertEqual(phase1.get(test_name), "PASS")
            self.assertIn(test_name, res.stdout)

    def test_fails_immediately_on_expanded_unit_test_failure(self):
        """Runner must fail immediately if any newly covered Phase 1 C++ test fails."""
        for failing_test in ("test_0_elements", "test_benchmarks", "test_hierarchical_1gpu", "test_runtime_simulated"):
            with self.subTest(failing_test=failing_test):
                for p in (self.invocations_log, os.path.join(self.runs_dir, "colab_status.json")):
                    if os.path.exists(p):
                        os.remove(p)
                self._create_mock_mpirun(fail_target=failing_test, fail_code=1)
                res = self._run_validation()
                self.assertNotEqual(res.returncode, 0)
                invocations = self._get_invocations()
                invoked_bins = [os.path.basename(a) for inv in invocations for a in inv["args"]]
                self.assertNotIn("test_async_halo_opencl", invoked_bins)
                self.assertNotIn("kneighbor", invoked_bins)
                with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                self.assertEqual(status_data["status"], "FAIL")
                phase1 = status_data["phases"]["phase1_unit_tests"]
                self.assertEqual(phase1["status"], "FAIL")
                self.assertEqual(phase1.get(failing_test), "FAIL")

    def test_fails_when_expanded_unit_test_binary_missing(self):
        """Runner must fail preflight check if any newly covered C++ test binary is missing."""
        os.remove(os.path.join(self.fake_test_bin_dir, "test_0_elements"))
        res = self._run_validation()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Missing required binary", res.stderr + res.stdout)

    def test_dry_run_includes_probe_integration(self):
        """--dry-run output must include topo_probe --synthetic and test_probe_runtime_integration."""
        res = self._run_validation(args=["--dry-run"])
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        combined = res.stdout + res.stderr
        self.assertIn("topo_probe", combined)
        self.assertIn("--synthetic", combined)
        self.assertIn("--output-json", combined)
        self.assertIn("test_probe_runtime_integration", combined)

    def test_probe_integration_handoff_and_status(self):
        """Runner must execute topo_probe --synthetic -> test_probe_runtime_integration for np1 and np2."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()

        probe_calls = [
            inv for inv in invocations
            if any(os.path.basename(a) == "topo_probe" for a in inv["args"])
            and "--synthetic" in inv["args"]
        ]
        integ_calls = [
            inv for inv in invocations
            if any(os.path.basename(a) == "test_probe_runtime_integration" for a in inv["args"])
        ]
        self.assertEqual(len(probe_calls), 2, f"Expected 2 topo_probe calls, got {len(probe_calls)}")
        self.assertEqual(len(integ_calls), 2, f"Expected 2 test_probe_runtime_integration calls, got {len(integ_calls)}")

        for np_str in ("1", "2"):
            p_match = [c for c in probe_calls if c["args"][c["args"].index("-np") + 1] == np_str]
            i_match = [c for c in integ_calls if c["args"][c["args"].index("-np") + 1] == np_str]
            self.assertEqual(len(p_match), 1)
            self.assertEqual(len(i_match), 1)
            p_args = p_match[0]["args"]
            self.assertIn("--synthetic", p_args)
            self.assertIn("--output-json", p_args)
            probe_json_path = p_args[p_args.index("--output-json") + 1]
            self.assertTrue(os.path.exists(probe_json_path), f"Missing probe JSON {probe_json_path}")
            self.assertEqual(i_match[0]["args"][-1], probe_json_path)
            self.assertTrue(os.path.exists(os.path.join(self.runs_dir, f"topo_probe_synthetic_np{np_str}.log")))
            self.assertTrue(os.path.exists(os.path.join(self.runs_dir, f"test_probe_runtime_integration_np{np_str}.log")))

        with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
            status_data = json.load(f)
        probe_phase = status_data["phases"].get("probe_integration", {})
        self.assertEqual(probe_phase.get("status"), "PASS")
        self.assertEqual(probe_phase.get("topo_probe_synthetic_np1"), "PASS")
        self.assertEqual(probe_phase.get("test_probe_runtime_integration_np1"), "PASS")
        self.assertEqual(probe_phase.get("topo_probe_synthetic_np2"), "PASS")
        self.assertEqual(probe_phase.get("test_probe_runtime_integration_np2"), "PASS")
        self.assertIn("topo_probe", res.stdout)
        self.assertIn("test_probe_runtime_integration", res.stdout)

    def test_probe_integration_fails_immediately_on_defect_or_failure(self):
        """Non-zero exit or missing/empty probe JSON must fail immediately before Phase 3."""
        cases = [
            ("topo_probe_fail", {"fail_target": "topo_probe", "fail_code": 1}, "topo_probe_synthetic_np1"),
            ("integ_fail", {"fail_target": "test_probe_runtime_integration", "fail_code": 1}, "test_probe_runtime_integration_np1"),
            ("json_missing_np1", {"probe_defect": "np1:missing"}, "topo_probe_synthetic_np1"),
            ("json_empty_np2", {"probe_defect": "np2:empty"}, "topo_probe_synthetic_np2"),
        ]
        for label, mock_kwargs, expected_fail_key in cases:
            with self.subTest(case=label):
                for entry in os.listdir(self.runs_dir):
                    os.remove(os.path.join(self.runs_dir, entry))
                if os.path.exists(self.invocations_log):
                    os.remove(self.invocations_log)
                self._create_mock_mpirun(**mock_kwargs)
                res = self._run_validation()
                self.assertNotEqual(res.returncode, 0, f"Expected failure for {label}")
                invoked_bins = [
                    os.path.basename(a)
                    for inv in self._get_invocations()
                    for a in inv["args"]
                ]
                self.assertNotIn("kneighbor", invoked_bins)
                self.assertNotIn("leanmd", invoked_bins)
                with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                self.assertEqual(status_data["status"], "FAIL")
                probe_phase = status_data["phases"].get("probe_integration", {})
                self.assertEqual(probe_phase.get("status"), "FAIL")
                self.assertEqual(probe_phase.get(expected_fail_key), "FAIL")

    def test_fails_when_probe_binaries_missing(self):
        """Runner must fail preflight check if topo_probe or test_probe_runtime_integration is missing."""
        for label, path_to_remove in (
            ("topo_probe", os.path.join(self.fake_bin_dir, "topo_probe")),
            ("test_probe_runtime_integration", os.path.join(self.fake_test_bin_dir, "test_probe_runtime_integration")),
        ):
            with self.subTest(missing=label):
                os.remove(path_to_remove)
                res = self._run_validation()
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("Missing required binary", res.stderr + res.stdout)
                with open(path_to_remove, "w", encoding="utf-8") as f:
                    f.write("#!/bin/sh\nexit 0\n")
                os.chmod(path_to_remove, 0o755)

    def test_dry_run_includes_hardware_profiling(self):
        """--dry-run output must include non-synthetic topo_probe and migration_profiler."""
        res = self._run_validation(args=["--dry-run"])
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        combined = res.stdout + res.stderr
        self.assertIn("Hardware Profiling", combined)
        self.assertIn("topo_probe_measured.json", combined)
        self.assertIn("migration_profiler", combined)
        self.assertIn("migration_profile.txt", combined)

    def test_fails_when_migration_profiler_missing(self):
        """Runner must fail preflight check if migration_profiler is missing."""
        os.remove(os.path.join(self.fake_bin_dir, "migration_profiler"))
        res = self._run_validation()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Missing required binary", res.stderr + res.stdout)

    def test_hardware_profiling_executes_measured_probe_and_migration_profiler(self):
        """Hardware profiling must run non-synthetic topo_probe and migration_profiler writing to RUNS_DIR."""
        res = self._run_validation()
        self.assertEqual(res.returncode, 0, f"Validation run failed: {res.stderr}\n{res.stdout}")
        invocations = self._get_invocations()

        measured_probe_calls = [
            inv for inv in invocations
            if any(os.path.basename(a) == "topo_probe" for a in inv["args"])
            and "--synthetic" not in inv["args"]
        ]
        self.assertEqual(len(measured_probe_calls), 1, f"Expected 1 measured topo_probe call, got {len(measured_probe_calls)}")
        p_args = measured_probe_calls[0]["args"]
        self.assertIn("--output-json", p_args)
        measured_json_path = p_args[p_args.index("--output-json") + 1]
        self.assertEqual(measured_json_path, os.path.join(self.runs_dir, "topo_probe_measured.json"))
        self.assertTrue(os.path.isfile(measured_json_path))
        with open(measured_json_path, "r", encoding="utf-8") as f:
            probe_data = json.load(f)
        self.assertIs(probe_data.get("synthetic"), False)

        profiler_calls = [
            inv for inv in invocations
            if any(os.path.basename(a) == "migration_profiler" for a in inv["args"])
        ]
        self.assertEqual(len(profiler_calls), 1, f"Expected 1 migration_profiler call, got {len(profiler_calls)}")
        migration_out_path = profiler_calls[0]["args"][-1]
        self.assertEqual(migration_out_path, os.path.join(self.runs_dir, "migration_profile.txt"))
        self.assertTrue(os.path.isfile(migration_out_path))
        self.assertGreater(os.path.getsize(migration_out_path), 0)

        self.assertTrue(os.path.isfile(os.path.join(self.runs_dir, "topo_probe_measured.log")))
        self.assertTrue(os.path.isfile(os.path.join(self.runs_dir, "migration_profiler.log")))

        with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
            status_data = json.load(f)
        hw_prof = status_data["phases"].get("hardware_profiling", {})
        self.assertEqual(hw_prof.get("status"), "PASS")
        self.assertEqual(hw_prof.get("topo_probe_measured"), "PASS")
        self.assertEqual(hw_prof.get("migration_profiler"), "PASS")
        self.assertEqual(hw_prof.get("topo_probe_json"), measured_json_path)
        self.assertEqual(hw_prof.get("migration_profile"), migration_out_path)

    def test_hardware_profiling_fails_immediately_on_error_or_defect(self):
        """Profiling failures or missing/empty/synthetic artifacts must fail hardware_profiling before Phase 3."""
        cases = [
            ("topo_probe_measured_fail", {"probe_defect": "measured:fail"}, "topo_probe_measured", "PENDING"),
            ("topo_probe_measured_missing", {"probe_defect": "measured:missing"}, "topo_probe_measured", "PENDING"),
            ("topo_probe_measured_empty", {"probe_defect": "measured:empty"}, "topo_probe_measured", "PENDING"),
            ("topo_probe_measured_synthetic", {"probe_defect": "measured:synthetic"}, "topo_probe_measured", "PENDING"),
            ("migration_profiler_fail", {"migration_defect": "fail"}, "migration_profiler", "PASS"),
            ("migration_profiler_missing", {"migration_defect": "missing"}, "migration_profiler", "PASS"),
            ("migration_profiler_empty", {"migration_defect": "empty"}, "migration_profiler", "PASS"),
        ]
        for label, mock_kwargs, failing_key, expected_probe_status in cases:
            with self.subTest(case=label):
                for entry in os.listdir(self.runs_dir):
                    os.remove(os.path.join(self.runs_dir, entry))
                if os.path.exists(self.invocations_log):
                    os.remove(self.invocations_log)
                self._create_mock_mpirun(**mock_kwargs)
                res = self._run_validation()
                self.assertNotEqual(res.returncode, 0, f"Expected failure for {label}")
                invoked_bins = [
                    os.path.basename(a)
                    for inv in self._get_invocations()
                    for a in inv["args"]
                ]
                self.assertNotIn("kneighbor", invoked_bins)
                self.assertNotIn("leanmd", invoked_bins)
                with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                self.assertEqual(status_data["status"], "FAIL")
                hw_prof = status_data["phases"].get("hardware_profiling", {})
                self.assertEqual(hw_prof.get("status"), "FAIL")
                self.assertEqual(hw_prof.get(failing_key), "FAIL")
                if failing_key == "migration_profiler":
                    self.assertEqual(hw_prof.get("topo_probe_measured"), expected_probe_status)
                else:
                    self.assertEqual(hw_prof.get("migration_profiler"), expected_probe_status)

    def _setup_example_binaries(self):
        examples_dir = os.path.join(self.temp_dir.name, "examples")
        rel_bins = (
            "quickstart_stencil1d/bin/quickstart_stencil1d",
            "multi_kernel/bin/multi_kernel",
            "his/bin/his",
            "his/bin/his_snapshots",
            "stencil2d/bin/stencil2d",
            "cardiac_tissue/bin/cardiac_tissue",
            "cardiac_tissue/bin/cardiac_snapshots",
        )
        for rel in rel_bins:
            full = os.path.join(examples_dir, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nexit 0\n")
            os.chmod(full, 0o755)
        return examples_dir

    def _create_mock_mpirun_for_examples(self, fail_example=None, vtk_defect=None):
        """Creates a mock mpirun supporting base validation plus scientific examples and VTK snapshots."""
        self._create_mock_mpirun()
        path = os.path.join(self.mock_bin, "mpirun")
        with open(path, "r", encoding="utf-8") as f:
            base_script = f.read()

        examples_hook = f"""
if [[ -n "{fail_example or ''}" && "$cmd_args" == *"{fail_example or ''}"* ]]; then
    echo "Simulated example failure for {fail_example}" >&2
    exit 1
fi

if [[ "$cmd_args" == *"his_snapshots"* || "$cmd_args" == *"cardiac_snapshots"* ]]; then
    snap_kind="his"
    vtk_prefix="his"
    if [[ "$cmd_args" == *"cardiac_snapshots"* ]]; then
        snap_kind="cardiac"
        vtk_prefix="tissue"
    fi
    out_dir=""
    args=("$@")
    for ((i=0; i<${{#args[@]}}; i++)); do
        if [[ "${{args[$i]}}" == "--output" ]]; then
            out_dir="${{args[$((i+1))]}}"
        fi
    done
    vdefect="{vtk_defect or ''}"
    if [[ -n "$out_dir" ]]; then
        mkdir -p "$out_dir"
        if [[ "$vdefect" == "${{snap_kind}}:missing" ]]; then
            :
        elif [[ "$vdefect" == "${{snap_kind}}:empty" ]]; then
            : > "${{out_dir}}/${{vtk_prefix}}_0000.vtk"
        else
            for idx in 0000 0001 0002; do
                printf "# vtk DataFile Version 3.0\\nHARMONY ${{snap_kind}}\\nASCII\\n" > "${{out_dir}}/${{vtk_prefix}}_${{idx}}.vtk"
            done
        fi
    fi
    exit 0
fi
"""
        patched = base_script.replace("\nexit 0\n", f"\n{examples_hook}\nexit 0\n")
        with open(path, "w", encoding="utf-8") as f:
            f.write(patched)
        os.chmod(path, 0o755)

    def test_dry_run_with_examples_shows_phase4_and_oversubscribe(self):
        """--examples --dry-run and --examples-only --dry-run must display Phase 4 example checks and VTK output."""
        examples_dir = self._setup_example_binaries()
        for flag in ("--examples", "--examples-only"):
            with self.subTest(flag=flag):
                res = self._run_validation(
                    args=[flag, "--dry-run"],
                    extra_env={"EXAMPLES_DIR": examples_dir},
                )
                self.assertEqual(res.returncode, 0, f"Dry-run ({flag}) failed: {res.stderr}\n{res.stdout}")
                combined = res.stdout + res.stderr
                self.assertIn("[DRY-RUN]", combined)
                self.assertIn("--oversubscribe", combined)
                for expected in (
                    "quickstart_stencil1d",
                    "multi_kernel",
                    "his",
                    "stencil2d",
                    "cardiac_tissue",
                    "his_snapshots",
                    "cardiac_snapshots",
                    "vtk_snapshots",
                ):
                    self.assertIn(expected, combined)
                self.assertEqual(len(self._get_invocations()), 0)

    def test_examples_suite_execution_oversubscribe_vtk_preservation_and_status_json(self):
        """--examples must execute all scientific example checks with --oversubscribe, preserve .vtk files, and record status."""
        examples_dir = self._setup_example_binaries()
        self._create_mock_mpirun_for_examples()
        res = self._run_validation(
            args=["--examples"],
            extra_env={"EXAMPLES_DIR": examples_dir},
        )
        self.assertEqual(res.returncode, 0, f"Examples validation failed: {res.stderr}\n{res.stdout}")

        invocations = self._get_invocations()
        for expected_bin in (
            "quickstart_stencil1d",
            "multi_kernel",
            "his",
            "stencil2d",
            "cardiac_tissue",
            "his_snapshots",
            "cardiac_snapshots",
        ):
            calls = [
                inv for inv in invocations
                if any(os.path.basename(a) == expected_bin for a in inv["args"])
            ]
            self.assertGreaterEqual(len(calls), 1, f"Expected invocation of {expected_bin}")
            for call in calls:
                self.assertIn("--oversubscribe", call["args"])
                self.assertIn("--allow-run-as-root", call["args"])
                self.assertEqual(call["args"][call["args"].index("-np") + 1], "2")

        his_vtk_dir = os.path.join(self.runs_dir, "vtk_snapshots", "his")
        cardiac_vtk_dir = os.path.join(self.runs_dir, "vtk_snapshots", "cardiac")
        his_vtks = sorted(f for f in os.listdir(his_vtk_dir) if f.endswith(".vtk"))
        cardiac_vtks = sorted(f for f in os.listdir(cardiac_vtk_dir) if f.endswith(".vtk"))
        self.assertEqual(his_vtks, ["his_0000.vtk", "his_0001.vtk", "his_0002.vtk"])
        self.assertEqual(cardiac_vtks, ["tissue_0000.vtk", "tissue_0001.vtk", "tissue_0002.vtk"])
        for p in [os.path.join(his_vtk_dir, f) for f in his_vtks] + [os.path.join(cardiac_vtk_dir, f) for f in cardiac_vtks]:
            self.assertGreater(os.path.getsize(p), 0, f"Preserved VTK file is empty: {p}")

        with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
            status_data = json.load(f)
        self.assertEqual(status_data["status"], "PASS")
        ex_phase = status_data["phases"].get("phase4_examples", {})
        self.assertEqual(ex_phase.get("status"), "PASS")
        self.assertEqual(ex_phase.get("vtk_snapshots_dir"), os.path.join(self.runs_dir, "vtk_snapshots"))
        self.assertEqual(ex_phase.get("his_vtk_count"), 3)
        self.assertEqual(ex_phase.get("cardiac_vtk_count"), 3)
        for key in (
            "quickstart_stencil1d",
            "multi_kernel",
            "his",
            "his_double",
            "stencil2d_map",
            "stencil2d_lu",
            "stencil2d_lu_default",
            "stencil2d_double_static",
            "cardiac_tissue",
            "his_snapshots",
            "cardiac_snapshots",
        ):
            self.assertEqual(ex_phase.get(key), "PASS", f"Expected PASS for {key}")

    def test_examples_only_preserves_prior_phases_and_fails_on_vtk_or_example_error(self):
        """--examples-only must preserve existing phase statuses and fail on example errors or missing/empty VTKs."""
        examples_dir = self._setup_example_binaries()
        self._create_mock_mpirun_for_examples()

        # First run base validation without examples to create colab_status.json
        res_base = self._run_validation()
        self.assertEqual(res_base.returncode, 0, f"Base validation failed: {res_base.stderr}")
        if os.path.exists(self.invocations_log):
            os.remove(self.invocations_log)

        # Now run --examples-only in the same RUNS_DIR
        res_ex = self._run_validation(
            args=["--examples-only"],
            extra_env={"EXAMPLES_DIR": examples_dir},
        )
        self.assertEqual(res_ex.returncode, 0, f"Examples-only failed: {res_ex.stderr}\n{res_ex.stdout}")
        invoked_bins = [os.path.basename(a) for inv in self._get_invocations() for a in inv["args"]]
        self.assertNotIn("test_topo_metrics", invoked_bins)
        self.assertNotIn("kneighbor", invoked_bins)
        self.assertIn("his_snapshots", invoked_bins)
        self.assertIn("cardiac_snapshots", invoked_bins)

        with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
            status_data = json.load(f)
        self.assertEqual(status_data["status"], "PASS")
        self.assertEqual(status_data["phases"]["phase1_unit_tests"]["status"], "PASS")
        self.assertEqual(status_data["phases"]["phase3_fast_benchmarks"]["status"], "PASS")
        self.assertEqual(status_data["phases"]["phase4_examples"]["status"], "PASS")

        # Failure cases: missing VTK, empty VTK, example binary exit non-zero
        for label, mock_kwargs, expected_key in (
            ("his_vtk_missing", {"vtk_defect": "his:missing"}, "his_snapshots"),
            ("cardiac_vtk_empty", {"vtk_defect": "cardiac:empty"}, "cardiac_snapshots"),
            ("stencil2d_fail", {"fail_example": "stencil2d"}, "stencil2d_map"),
        ):
            with self.subTest(case=label):
                self._create_mock_mpirun_for_examples(**mock_kwargs)
                res_fail = self._run_validation(
                    args=["--examples-only"],
                    extra_env={"EXAMPLES_DIR": examples_dir},
                )
                self.assertNotEqual(res_fail.returncode, 0, f"Expected failure for {label}")
                with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
                    fail_status = json.load(f)
                self.assertEqual(fail_status["status"], "FAIL")
                self.assertEqual(fail_status["phases"]["phase4_examples"]["status"], "FAIL")
                self.assertEqual(fail_status["phases"]["phase4_examples"][expected_key], "FAIL")

    def test_examples_fails_when_example_binary_missing(self):
        """--examples must fail preflight check if any required example binary is missing."""
        examples_dir = self._setup_example_binaries()
        os.remove(os.path.join(examples_dir, "his", "bin", "his_snapshots"))
        res = self._run_validation(
            args=["--examples-only"],
            extra_env={"EXAMPLES_DIR": examples_dir},
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Missing required", res.stderr + res.stdout)
        self.assertIn("his_snapshots", res.stderr + res.stdout)

    def test_missing_cli_option_value_reports_clear_error(self):
        """Value-taking CLI options with missing values must fail cleanly instead of triggering set -u unbound variable."""
        value_opts = (
            "--examples-dir",
            "--examples-ranks",
            "--bin-dir",
            "--test-bin-dir",
            "--runs-dir",
            "--steps",
            "--iterations",
            "--interval",
            "--balance-interval",
            "--n",
            "--device",
            "--launcher",
        )
        for opt in value_opts:
            with self.subTest(opt=opt):
                res = self._run_validation(args=[opt])
                self.assertNotEqual(res.returncode, 0)
                combined = res.stderr + res.stdout
                self.assertNotIn("unbound variable", combined.lower())
                self.assertIn(opt, combined)
                self.assertIn("requires an argument", combined.lower())

    def test_no_telemetry_and_telemetry_flags(self):
        """--no-telemetry must disable Phase 3 telemetry sampling while --telemetry and default keep it enabled."""
        pid_file = os.path.join(self.temp_dir.name, "no_tel_smi.txt")
        self._create_mock_nvidia_smi(pid_log_file=pid_file)

        res_dry = self._run_validation(args=["--dry-run", "--no-telemetry"])
        self.assertEqual(res_dry.returncode, 0, f"Dry-run --no-telemetry failed: {res_dry.stderr}")
        self.assertIn("disabled", (res_dry.stdout + res_dry.stderr).lower())

        res_off = self._run_validation(args=["--no-telemetry"])
        self.assertEqual(res_off.returncode, 0, f"--no-telemetry failed: {res_off.stderr}\n{res_off.stdout}")
        self.assertFalse(os.path.exists(pid_file), "nvidia-smi must not run with --no-telemetry")
        self.assertFalse(os.path.exists(os.path.join(self.runs_dir, "hardware_telemetry.log")))
        with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
            status_off = json.load(f)
        self.assertEqual(status_off["status"], "PASS")
        self.assertIs(status_off["telemetry"].get("enabled"), False)
        self.assertIsNone(status_off["telemetry"]["log_file"])
        self.assertEqual(status_off["telemetry"]["sample_count"], 0)
        self.assertFalse(status_off["telemetry"]["throttling_detected"])

        res_on = self._run_validation(args=["--telemetry"], extra_env={"TELEMETRY_INTERVAL_S": "0.1"})
        self.assertEqual(res_on.returncode, 0, f"--telemetry failed: {res_on.stderr}\n{res_on.stdout}")
        self.assertTrue(os.path.exists(os.path.join(self.runs_dir, "hardware_telemetry.log")))
        with open(os.path.join(self.runs_dir, "colab_status.json"), "r", encoding="utf-8") as f:
            status_on = json.load(f)
        self.assertIs(status_on["telemetry"].get("enabled"), True)
        self.assertGreaterEqual(status_on["telemetry"]["sample_count"], 1)

    def test_dry_run_command_lines_align_with_runtime_flags(self):
        """--dry-run planned mpirun lines must include --allow-run-as-root --oversubscribe and Phase 3 CSV/device flags."""
        res = self._run_validation(args=["--dry-run", "--device", "gpu"])
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}")
        combined = res.stdout + res.stderr
        mpirun_lines = [line for line in combined.splitlines() if line.strip().startswith("- mpirun")]
        self.assertGreaterEqual(len(mpirun_lines), 19)
        for line in mpirun_lines:
            self.assertIn("--allow-run-as-root", line, f"Missing --allow-run-as-root in: {line}")
            self.assertIn("--oversubscribe", line, f"Missing --oversubscribe in: {line}")
        phase3_lines = [line for line in mpirun_lines if "kneighbor" in line or "leanmd" in line]
        self.assertEqual(len(phase3_lines), 4)
        for line in phase3_lines:
            self.assertIn("--output-csv", line)
            self.assertIn("--report-csv", line)
            self.assertIn("--device gpu", line)


if __name__ == "__main__":
    unittest.main()
