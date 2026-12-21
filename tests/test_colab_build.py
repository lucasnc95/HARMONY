"""Unit tests for colab/build.sh Pre-Cluster Validation build wrapper."""

import json
import os
import subprocess
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD_SCRIPT = os.path.join(REPO_ROOT, "colab", "build.sh")

EXPECTED_BINARIES = [
    "topo_probe",
    "migration_profiler",
    "kneighbor",
    "leanmd",
]
EXPECTED_TEST_BINARIES = [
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


class TestColabBuild(unittest.TestCase):
    """Test suite for colab/build.sh delegating to ./build.sh targets."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.bin_dir = os.path.join(self.temp_dir.name, "bin")
        self.test_bin_dir = os.path.join(self.temp_dir.name, "tests_bin")
        self.mock_build = os.path.join(self.temp_dir.name, "mock_build.sh")
        self.log_file = os.path.join(self.temp_dir.name, "build_call.json")
        os.makedirs(self.bin_dir, exist_ok=True)
        os.makedirs(self.test_bin_dir, exist_ok=True)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_mock_build(self, exit_code: int = 0, create_binaries: bool = True, omit_binaries=None):
        omit = set(omit_binaries or [])
        create_block = ""
        if create_binaries:
            lines = []
            for b in EXPECTED_BINARIES:
                if b in omit:
                    continue
                p = os.path.join(self.bin_dir, b)
                lines.append(f'printf "#!/bin/sh\\nexit 0\\n" > "{p}" && chmod +x "{p}"')
            for tb in EXPECTED_TEST_BINARIES:
                if tb in omit:
                    continue
                p = os.path.join(self.test_bin_dir, tb)
                lines.append(f'printf "#!/bin/sh\\nexit 0\\n" > "{p}" && chmod +x "{p}"')
            create_block = "\n".join(lines)

        script = f"""#!/usr/bin/env bash
set -euo pipefail
python3 -c '
import json, os, sys
record = {{
    "args": sys.argv[1:],
    "MPICXX": os.environ.get("MPICXX", ""),
    "EXTRA_CXXFLAGS": os.environ.get("EXTRA_CXXFLAGS", ""),
    "OPENCL_INCLUDE_DIR": os.environ.get("OPENCL_INCLUDE_DIR", ""),
    "OPENCL_LIBRARY_DIR": os.environ.get("OPENCL_LIBRARY_DIR", ""),
    "CL_TARGET_OPENCL_VERSION": os.environ.get("CL_TARGET_OPENCL_VERSION", ""),
}}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(record, f)
' "{self.log_file}" "$@"
{create_block}
exit {exit_code}
"""
        with open(self.mock_build, "w", encoding="utf-8") as f:
            f.write(script)
        os.chmod(self.mock_build, 0o755)

    def _run_build(self, args=None, extra_env=None):
        cmd = ["bash", BUILD_SCRIPT]
        if args:
            cmd.extend(args)

        env = os.environ.copy()
        env["BIN_DIR"] = self.bin_dir
        env["TEST_BIN_DIR"] = self.test_bin_dir
        if extra_env:
            env.update(extra_env)

        return subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_file_exists_and_shebang(self):
        """colab/build.sh must exist and declare a bash shebang."""
        self.assertTrue(os.path.isfile(BUILD_SCRIPT), f"Missing {BUILD_SCRIPT}")
        with open(BUILD_SCRIPT, "r", encoding="utf-8") as f:
            self.assertEqual(f.readline().strip(), "#!/usr/bin/env bash")

    def test_bash_syntax_valid(self):
        """colab/build.sh must pass bash -n syntax validation."""
        result = subprocess.run(
            ["bash", "-n", BUILD_SCRIPT],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"Syntax error: {result.stderr}")

    def test_dry_run_flag(self):
        """--dry-run should display ./build.sh targets and expected binaries without compiling."""
        self._create_mock_build()
        res = self._run_build(
            args=["--dry-run"],
            extra_env={"BUILD_SCRIPT": self.mock_build},
        )
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        combined = res.stdout + res.stderr
        self.assertIn("[DRY-RUN]", combined)
        for target in ("lib", "tools", "benchmarks", "tests"):
            self.assertIn(target, combined)
        for binary in EXPECTED_BINARIES + EXPECTED_TEST_BINARIES:
            self.assertIn(binary, combined)
        self.assertFalse(os.path.exists(self.log_file), "Build script must not run during --dry-run")

    def test_dry_run_env_var(self):
        """COLAB_BUILD_DRY_RUN=1 should trigger dry-run mode."""
        self._create_mock_build()
        res = self._run_build(
            extra_env={
                "BUILD_SCRIPT": self.mock_build,
                "COLAB_BUILD_DRY_RUN": "1",
            }
        )
        self.assertEqual(res.returncode, 0, f"Dry-run env failed: {res.stderr}")
        self.assertIn("[DRY-RUN]", res.stdout + res.stderr)
        self.assertFalse(os.path.exists(self.log_file))

    def test_invokes_build_sh_with_refactored_targets(self):
        """Must invoke ./build.sh with lib, tools, benchmarks, and tests targets."""
        self._create_mock_build()
        res = self._run_build(extra_env={"BUILD_SCRIPT": self.mock_build})
        self.assertEqual(res.returncode, 0, f"Build failed: {res.stderr}\n{res.stdout}")
        self.assertTrue(os.path.isfile(self.log_file))

        with open(self.log_file, "r", encoding="utf-8") as f:
            record = json.load(f)
        for target in ("lib", "tools", "benchmarks", "tests"):
            self.assertIn(target, record["args"], f"Missing target {target}: {record['args']}")

    def test_forwards_compiler_and_opencl_env_vars(self):
        """Should forward CXX/MPICXX, CXXFLAGS/EXTRA_CXXFLAGS, and OpenCL env vars."""
        self._create_mock_build()
        res = self._run_build(
            args=["-d", "-j", "4"],
            extra_env={
                "BUILD_SCRIPT": self.mock_build,
                "CXX": "custom-mpicxx",
                "CXXFLAGS": "-DFOO=1",
                "OPENCL_INCLUDE_DIR": "/opt/ocl/include",
                "OPENCL_LIBRARY_DIR": "/opt/ocl/lib",
                "CL_TARGET_OPENCL_VERSION": "300",
            },
        )
        self.assertEqual(res.returncode, 0, f"Build failed: {res.stderr}\n{res.stdout}")
        with open(self.log_file, "r", encoding="utf-8") as f:
            record = json.load(f)
        self.assertIn("-d", record["args"])
        self.assertIn("-j", record["args"])
        self.assertIn("4", record["args"])
        self.assertEqual(record["MPICXX"], "custom-mpicxx")
        self.assertEqual(record["EXTRA_CXXFLAGS"], "-DFOO=1")
        self.assertEqual(record["OPENCL_INCLUDE_DIR"], "/opt/ocl/include")
        self.assertEqual(record["OPENCL_LIBRARY_DIR"], "/opt/ocl/lib")
        self.assertEqual(record["CL_TARGET_OPENCL_VERSION"], "300")

    def test_fails_when_build_script_fails(self):
        """Should exit non-zero immediately if ./build.sh returns non-zero."""
        self._create_mock_build(exit_code=2, create_binaries=False)
        res = self._run_build(extra_env={"BUILD_SCRIPT": self.mock_build})
        self.assertNotEqual(res.returncode, 0)

    def test_fails_when_expected_binary_missing(self):
        """Should fail if expected binaries are not present after build."""
        self._create_mock_build(exit_code=0, create_binaries=False)
        res = self._run_build(extra_env={"BUILD_SCRIPT": self.mock_build})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Missing", res.stderr + res.stdout)

    def test_fails_when_migration_profiler_missing(self):
        """Should fail when migration_profiler is missing even if other binaries exist."""
        self._create_mock_build(exit_code=0, create_binaries=True, omit_binaries={"migration_profiler"})
        res = self._run_build(extra_env={"BUILD_SCRIPT": self.mock_build})
        self.assertNotEqual(res.returncode, 0)
        combined = res.stderr + res.stdout
        self.assertIn("Missing", combined)
        self.assertIn("migration_profiler", combined)

    def test_fails_when_migration_profiler_not_executable(self):
        """Should fail when migration_profiler exists but lacks executable permission."""
        mp_path = os.path.join(self.bin_dir, "migration_profiler")
        self._create_mock_build(exit_code=0, create_binaries=True, omit_binaries={"migration_profiler"})
        with open(mp_path, "w", encoding="utf-8") as f:
            f.write("#!/bin/sh\nexit 0\n")
        os.chmod(mp_path, 0o644)
        res = self._run_build(extra_env={"BUILD_SCRIPT": self.mock_build})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("migration_profiler", res.stderr + res.stdout)

    def test_fails_when_expanded_test_binary_missing(self):
        """Should fail when any newly covered C++ test binary is missing after build."""
        for tb in (
            "test_0_elements",
            "test_benchmarks",
            "test_hierarchical_1gpu",
            "test_runtime_simulated",
            "test_probe_runtime_integration",
        ):
            with self.subTest(test_binary=tb):
                for entry in os.listdir(self.test_bin_dir):
                    os.remove(os.path.join(self.test_bin_dir, entry))
                self._create_mock_build(exit_code=0, create_binaries=True, omit_binaries={tb})
                res = self._run_build(extra_env={"BUILD_SCRIPT": self.mock_build})
                self.assertNotEqual(res.returncode, 0, f"Expected failure when {tb} is missing")
                self.assertIn(tb, res.stderr + res.stdout)

    def test_examples_dry_run_displays_target_and_binaries(self):
        """--examples --dry-run must display the examples target and all expected example binaries."""
        examples_dir = os.path.join(self.temp_dir.name, "examples")
        os.makedirs(examples_dir, exist_ok=True)
        self._create_mock_build()
        res = self._run_build(
            args=["--examples", "--dry-run"],
            extra_env={
                "BUILD_SCRIPT": self.mock_build,
                "EXAMPLES_DIR": examples_dir,
            },
        )
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        combined = res.stdout + res.stderr
        self.assertIn("[DRY-RUN]", combined)
        self.assertIn("examples", combined)
        for rel_bin in (
            "quickstart_stencil1d/bin/quickstart_stencil1d",
            "multi_kernel/bin/multi_kernel",
            "his/bin/his",
            "his/bin/his_snapshots",
            "stencil2d/bin/stencil2d",
            "cardiac_tissue/bin/cardiac_tissue",
            "cardiac_tissue/bin/cardiac_snapshots",
        ):
            self.assertIn(rel_bin, combined)
        self.assertFalse(os.path.exists(self.log_file), "Build script must not run during --dry-run")

    def test_examples_flag_and_env_invoke_build_sh_and_verify_binaries(self):
        """--examples and COLAB_BUILD_EXAMPLES=1 must pass examples to ./build.sh and verify binaries."""
        example_rel_bins = (
            "quickstart_stencil1d/bin/quickstart_stencil1d",
            "multi_kernel/bin/multi_kernel",
            "his/bin/his",
            "his/bin/his_snapshots",
            "stencil2d/bin/stencil2d",
            "cardiac_tissue/bin/cardiac_tissue",
            "cardiac_tissue/bin/cardiac_snapshots",
        )
        for mode, args, extra_flag in (
            ("cli", ["--examples"], {}),
            ("env", [], {"COLAB_BUILD_EXAMPLES": "1"}),
        ):
            with self.subTest(mode=mode):
                examples_dir = os.path.join(self.temp_dir.name, f"examples_{mode}")
                os.makedirs(examples_dir, exist_ok=True)
                self._create_mock_build()
                # Extend mock_build to also emit the compiled example binaries
                with open(self.mock_build, "r", encoding="utf-8") as f:
                    mock_src = f.read()
                create_ex = []
                for rel in example_rel_bins:
                    full = os.path.join(examples_dir, rel)
                    create_ex.append(f'mkdir -p "{os.path.dirname(full)}"')
                    create_ex.append(f'printf "#!/bin/sh\\nexit 0\\n" > "{full}" && chmod +x "{full}"')
                mock_src = mock_src.replace(
                    "exit 0\n",
                    "\n".join(create_ex) + "\nexit 0\n",
                )
                with open(self.mock_build, "w", encoding="utf-8") as f:
                    f.write(mock_src)
                os.chmod(self.mock_build, 0o755)

                if os.path.exists(self.log_file):
                    os.remove(self.log_file)
                env = {"BUILD_SCRIPT": self.mock_build, "EXAMPLES_DIR": examples_dir, **extra_flag}
                res = self._run_build(args=args, extra_env=env)
                self.assertEqual(res.returncode, 0, f"Examples build ({mode}) failed: {res.stderr}\n{res.stdout}")
                with open(self.log_file, "r", encoding="utf-8") as f:
                    record = json.load(f)
                for target in ("lib", "tools", "benchmarks", "tests", "examples"):
                    self.assertIn(target, record["args"])

    def test_examples_build_fails_when_example_binary_missing(self):
        """--examples must fail if any compiled example binary is missing or not executable."""
        example_rel_bins = (
            "quickstart_stencil1d/bin/quickstart_stencil1d",
            "multi_kernel/bin/multi_kernel",
            "his/bin/his",
            "his/bin/his_snapshots",
            "stencil2d/bin/stencil2d",
            "cardiac_tissue/bin/cardiac_tissue",
            "cardiac_tissue/bin/cardiac_snapshots",
        )
        for missing_rel in ("his/bin/his_snapshots", "cardiac_tissue/bin/cardiac_snapshots", "stencil2d/bin/stencil2d"):
            with self.subTest(missing=missing_rel):
                examples_dir = os.path.join(self.temp_dir.name, "examples_missing")
                if os.path.exists(examples_dir):
                    for root_p, _, files_p in os.walk(examples_dir):
                        for fn in files_p:
                            os.remove(os.path.join(root_p, fn))
                os.makedirs(examples_dir, exist_ok=True)
                self._create_mock_build()
                with open(self.mock_build, "r", encoding="utf-8") as f:
                    mock_src = f.read()
                create_ex = []
                for rel in example_rel_bins:
                    if rel == missing_rel:
                        continue
                    full = os.path.join(examples_dir, rel)
                    create_ex.append(f'mkdir -p "{os.path.dirname(full)}"')
                    create_ex.append(f'printf "#!/bin/sh\\nexit 0\\n" > "{full}" && chmod +x "{full}"')
                mock_src = mock_src.replace("exit 0\n", "\n".join(create_ex) + "\nexit 0\n")
                with open(self.mock_build, "w", encoding="utf-8") as f:
                    f.write(mock_src)
                os.chmod(self.mock_build, 0o755)

                res = self._run_build(
                    args=["--examples"],
                    extra_env={"BUILD_SCRIPT": self.mock_build, "EXAMPLES_DIR": examples_dir},
                )
                self.assertNotEqual(res.returncode, 0, f"Expected failure when {missing_rel} is missing")
                self.assertIn(os.path.basename(missing_rel), res.stderr + res.stdout)

    def _create_mock_build_all(
        self,
        examples_dir: str,
        lib_dir: str,
        omit_lib: bool = False,
        omit_example=None,
    ):
        example_rel_bins = (
            "quickstart_stencil1d/bin/quickstart_stencil1d",
            "multi_kernel/bin/multi_kernel",
            "his/bin/his",
            "his/bin/his_snapshots",
            "stencil2d/bin/stencil2d",
            "cardiac_tissue/bin/cardiac_tissue",
            "cardiac_tissue/bin/cardiac_snapshots",
        )
        self._create_mock_build()
        with open(self.mock_build, "r", encoding="utf-8") as f:
            mock_src = f.read()
        extras = []
        if not omit_lib:
            extras.append(f'mkdir -p "{lib_dir}" && printf "archive" > "{os.path.join(lib_dir, "libharmony.a")}"')
        for rel in example_rel_bins:
            if rel == omit_example:
                continue
            full = os.path.join(examples_dir, rel)
            extras.append(f'mkdir -p "{os.path.dirname(full)}"')
            extras.append(f'printf "#!/bin/sh\\nexit 0\\n" > "{full}" && chmod +x "{full}"')
        mock_src = mock_src.replace("exit 0\n", "\n".join(extras) + "\nexit 0\n")
        with open(self.mock_build, "w", encoding="utf-8") as f:
            f.write(mock_src)
        os.chmod(self.mock_build, 0o755)

    def test_all_flag_and_env_invoke_unified_all_target(self):
        """--all and COLAB_BUILD_ALL=1 invoke ./build.sh all and verify libharmony.a and all example binaries."""
        for mode, args, extra_flag in (
            ("cli", ["--all"], {}),
            ("env", [], {"COLAB_BUILD_ALL": "1"}),
        ):
            with self.subTest(mode=mode):
                examples_dir = os.path.join(self.temp_dir.name, f"all_examples_{mode}")
                lib_dir = os.path.join(self.temp_dir.name, f"all_lib_{mode}")
                os.makedirs(examples_dir, exist_ok=True)
                os.makedirs(lib_dir, exist_ok=True)
                self._create_mock_build_all(examples_dir, lib_dir)
                if os.path.exists(self.log_file):
                    os.remove(self.log_file)
                res = self._run_build(
                    args=args,
                    extra_env={
                        "BUILD_SCRIPT": self.mock_build,
                        "EXAMPLES_DIR": examples_dir,
                        "LIB_DIR": lib_dir,
                        **extra_flag,
                    },
                )
                self.assertEqual(res.returncode, 0, f"All build ({mode}) failed: {res.stderr}\n{res.stdout}")
                with open(self.log_file, "r", encoding="utf-8") as f:
                    record = json.load(f)
                self.assertEqual(record["args"][1:], ["all"])

    def test_all_dry_run_displays_all_target_and_five_scientific_workloads(self):
        """--all --dry-run displays the unified all target, libharmony.a, and all 5 scientific workloads."""
        examples_dir = os.path.join(self.temp_dir.name, "dry_examples")
        lib_dir = os.path.join(self.temp_dir.name, "dry_lib")
        self._create_mock_build()
        res = self._run_build(
            args=["--all", "--dry-run"],
            extra_env={
                "BUILD_SCRIPT": self.mock_build,
                "EXAMPLES_DIR": examples_dir,
                "LIB_DIR": lib_dir,
            },
        )
        self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
        combined = res.stdout + res.stderr
        self.assertIn(f"Command: {self.mock_build} all", combined)
        self.assertIn(os.path.join(lib_dir, "libharmony.a"), combined)
        for workload in ("his=", "ocean=", "lu=", "map=", "cardiac_tissue="):
            self.assertIn(workload, combined)
        for rel_bin in (
            "his/bin/his",
            "stencil2d/bin/stencil2d",
            "cardiac_tissue/bin/cardiac_tissue",
        ):
            self.assertIn(rel_bin, combined)
        self.assertFalse(os.path.exists(self.log_file), "Build script must not run during --dry-run")

    def test_all_build_fails_when_lib_or_scientific_workload_missing(self):
        """--all must fail if libharmony.a or any scientific workload binary is missing."""
        for label, omit_lib, omit_example, expected_name in (
            ("missing_lib", True, None, "libharmony.a"),
            ("missing_his", False, "his/bin/his", "his"),
            ("missing_stencil2d", False, "stencil2d/bin/stencil2d", "stencil2d"),
            ("missing_cardiac", False, "cardiac_tissue/bin/cardiac_tissue", "cardiac_tissue"),
        ):
            with self.subTest(case=label):
                examples_dir = os.path.join(self.temp_dir.name, f"fail_ex_{label}")
                lib_dir = os.path.join(self.temp_dir.name, f"fail_lib_{label}")
                os.makedirs(examples_dir, exist_ok=True)
                os.makedirs(lib_dir, exist_ok=True)
                self._create_mock_build_all(
                    examples_dir,
                    lib_dir,
                    omit_lib=omit_lib,
                    omit_example=omit_example,
                )
                res = self._run_build(
                    args=["--all"],
                    extra_env={
                        "BUILD_SCRIPT": self.mock_build,
                        "EXAMPLES_DIR": examples_dir,
                        "LIB_DIR": lib_dir,
                    },
                )
                self.assertNotEqual(res.returncode, 0, f"Expected failure for {label}")
                self.assertIn(expected_name, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
