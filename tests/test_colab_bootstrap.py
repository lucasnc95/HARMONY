"""Unit tests for colab/bootstrap.sh environment bootstrap and GPU discovery."""

import os
import stat
import subprocess
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BOOTSTRAP_PATH = os.path.join(REPO_ROOT, "colab", "bootstrap.sh")


class TestColabBootstrap(unittest.TestCase):
    """Test suite for Colab environment bootstrap script."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.mock_bin = os.path.join(self.temp_dir.name, "mock_bin")
        os.makedirs(self.mock_bin, exist_ok=True)
        # Pass-through mock sudo so passwordless `sudo -n true` paths run
        # unprivileged with mock_bin preserved on PATH instead of real sudo.
        self._create_mock(
            "sudo",
            'while [[ "${1:-}" == -* ]]; do shift; done\nexec "$@"',
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_mock(self, name: str, script_content: str):
        path = os.path.join(self.mock_bin, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"#!/usr/bin/env bash\n{script_content}\n")
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IEXEC)
        return path

    def _run_bootstrap(self, args=None, extra_env=None):
        env = os.environ.copy()
        env["BOOTSTRAP_SKIP_APT"] = "1"
        env["PATH"] = f"{self.mock_bin}:{env['PATH']}"

        isolated_home = os.path.join(self.temp_dir.name, "home")
        isolated_etc = os.path.join(self.temp_dir.name, "etc")
        isolated_env_file = os.path.join(isolated_etc, "environment")
        isolated_profile_dir = os.path.join(isolated_etc, "profile.d")
        isolated_vendor_dir = os.path.join(isolated_etc, "OpenCL", "vendors")

        os.makedirs(isolated_home, exist_ok=True)
        os.makedirs(isolated_profile_dir, exist_ok=True)
        os.makedirs(isolated_vendor_dir, exist_ok=True)
        for path in (isolated_env_file, os.path.join(isolated_home, ".bashrc")):
            if not os.path.exists(path):
                with open(path, "a", encoding="utf-8"):
                    pass

        env["HOME"] = isolated_home
        env["ENV_FILE"] = isolated_env_file
        env["OPENMPI_PROFILE_DIR"] = isolated_profile_dir
        env["OPENCL_VENDOR_DIR"] = isolated_vendor_dir

        if extra_env:
            env.update(extra_env)

        cmd = ["bash", BOOTSTRAP_PATH]
        if args:
            cmd.extend(args)

        return subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_file_exists_and_shebang(self):
        """colab/bootstrap.sh must exist and declare a bash shebang."""
        self.assertTrue(os.path.isfile(BOOTSTRAP_PATH), f"Missing {BOOTSTRAP_PATH}")
        with open(BOOTSTRAP_PATH, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        self.assertEqual(first_line, "#!/usr/bin/env bash")

    def test_bash_syntax_valid(self):
        """colab/bootstrap.sh must pass bash -n syntax validation."""
        result = subprocess.run(
            ["bash", "-n", BOOTSTRAP_PATH],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"Syntax error: {result.stderr}")

    def test_fails_when_nvidia_smi_missing(self):
        """Should fail with diagnostic error if nvidia-smi is not found."""
        clean_path = ":".join(
            p for p in os.environ.get("PATH", "").split(":")
            if not os.path.exists(os.path.join(p, "nvidia-smi"))
        )

        res = self._run_bootstrap(extra_env={"PATH": f"{self.mock_bin}:{clean_path}"})
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("nvidia-smi", (res.stderr + res.stdout).lower())

    def test_fails_when_nvidia_smi_errors(self):
        """Should fail if nvidia-smi exits non-zero (driver error)."""
        self._create_mock("nvidia-smi", "echo 'NVIDIA-SMI has failed' >&2; exit 1")
        self._create_mock("clinfo", "exit 0")

        res = self._run_bootstrap()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("nvidia-smi", (res.stderr + res.stdout).lower())

    def test_fails_when_clinfo_missing(self):
        """Should fail if nvidia-smi succeeds but clinfo is not available."""
        self._create_mock(
            "nvidia-smi",
            "echo 'Tesla T4, 535.104.05, 15360 MiB'"
        )
        self._create_mock("clinfo", "echo 'clinfo: command not found' >&2; exit 127")

        res = self._run_bootstrap()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("clinfo", (res.stderr + res.stdout).lower())

    def test_fails_when_zero_opencl_platforms(self):
        """Should fail if clinfo finds zero platforms or empty device list."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        self._create_mock("clinfo", "echo 'Number of platforms: 0'; echo '0 platforms'")

        res = self._run_bootstrap()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("platform", (res.stderr + res.stdout).lower())

    def test_guards_against_cpu_only_fallback(self):
        """Should reject environment when OpenCL only provides CPU devices."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: Portable Computing Language'\n"
            "  echo ' `-- Device #0: pthread-AMD EPYC 7B12'\n"
            "else\n"
            "  echo 'Platform Name: Portable Computing Language'\n"
            "  echo 'Device Name: pthread-AMD EPYC 7B12'\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_CPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_clinfo)

        res = self._run_bootstrap()
        self.assertNotEqual(res.returncode, 0)
        output = (res.stderr + res.stdout).lower()
        self.assertTrue(
            "cpu-only" in output or "gpu" in output or "fallback" in output,
            f"Expected CPU fallback diagnostic, got: {res.stderr}\n{res.stdout}",
        )

    def test_valid_gpu_environment_succeeds(self):
        """Should succeed (exit 0) when valid NVIDIA GPU and OpenCL GPU device exist."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "else\n"
            "  echo 'Platform Name: NVIDIA CUDA'\n"
            "  echo 'Device Name: Tesla T4'\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_clinfo)

        res = self._run_bootstrap()
        self.assertEqual(res.returncode, 0, f"Failed with: {res.stderr}\n{res.stdout}")
        output = res.stdout.lower()
        self.assertIn("tesla t4", output)
        self.assertIn("success", output)

    def test_ompi_root_flags_configured(self):
        """colab/bootstrap.sh must configure OMPI root execution flags."""
        with open(BOOTSTRAP_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("OMPI_ALLOW_RUN_AS_ROOT=1", content)
        self.assertIn("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1", content)

    def test_idempotent_execution(self):
        """Running bootstrap twice in a valid environment succeeds both times."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "else\n"
            "  echo 'Platform Name: NVIDIA CUDA'\n"
            "  echo 'Device Name: Tesla T4'\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_clinfo)

        res1 = self._run_bootstrap()
        self.assertEqual(res1.returncode, 0)

        res2 = self._run_bootstrap()
        self.assertEqual(res2.returncode, 0)

    def test_nvidia_icd_file_creation(self):
        """Verifies ensure_nvidia_icd creates nvidia.icd when missing."""
        vendor_dir = os.path.join(self.temp_dir.name, "vendors")
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "else\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_clinfo)

        res = self._run_bootstrap(extra_env={"OPENCL_VENDOR_DIR": vendor_dir})
        self.assertEqual(res.returncode, 0)
        icd_file = os.path.join(vendor_dir, "nvidia.icd")
        self.assertTrue(os.path.isfile(icd_file), f"Expected {icd_file} to exist")
        with open(icd_file, "r", encoding="utf-8") as f:
            self.assertIn("libnvidia-opencl.so.1", f.read())

    def test_env_and_profile_persistence(self):
        """Verifies OMPI flags are written to mock env file and profile dir."""
        test_env_file = os.path.join(self.temp_dir.name, "test_env")
        test_profile_dir = os.path.join(self.temp_dir.name, "test_profile_d")
        os.makedirs(test_profile_dir, exist_ok=True)
        with open(test_env_file, "w", encoding="utf-8") as f:
            f.write("# initial env\n")

        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "else\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_clinfo)

        res = self._run_bootstrap(extra_env={
            "ENV_FILE": test_env_file,
            "OPENMPI_PROFILE_DIR": test_profile_dir,
        })
        self.assertEqual(res.returncode, 0)

        with open(test_env_file, "r", encoding="utf-8") as f:
            env_content = f.read()
        self.assertIn("OMPI_ALLOW_RUN_AS_ROOT=1", env_content)
        self.assertIn("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1", env_content)

        profile_script = os.path.join(test_profile_dir, "openmpi_root.sh")
        self.assertTrue(os.path.isfile(profile_script))
        with open(profile_script, "r", encoding="utf-8") as f:
            profile_content = f.read()
        self.assertIn("export OMPI_ALLOW_RUN_AS_ROOT=1", profile_content)

    def test_apt_install_packages_invoked(self):
        """Verifies apt-get is called with required packages when not skipped."""
        log_file = os.path.join(self.temp_dir.name, "apt.log")
        mock_apt = (
            f"echo \"$*\" >> '{log_file}'\n"
            "exit 0\n"
        )
        self._create_mock("apt-get", mock_apt)
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "else\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_clinfo)

        res = self._run_bootstrap(extra_env={"BOOTSTRAP_SKIP_APT": "0"})
        self.assertEqual(res.returncode, 0)
        self.assertTrue(os.path.isfile(log_file), "apt-get was not called")
        with open(log_file, "r", encoding="utf-8") as f:
            apt_invocations = f.read()

        for pkg in [
            "build-essential",
            "openmpi-bin",
            "libopenmpi-dev",
            "ocl-icd-opencl-dev",
            "opencl-headers",
            "clinfo",
        ]:
            self.assertIn(pkg, apt_invocations, f"Package {pkg} was not requested via apt-get")

    def test_passwordless_sudo_mock_isolates_apt_and_icd(self):
        """With sudo -n true succeeding via mock sudo, apt-get mock runs and nvidia.icd is removable."""
        sudo_log = os.path.join(self.temp_dir.name, "sudo.log")
        apt_log = os.path.join(self.temp_dir.name, "apt.log")
        vendor_dir = os.path.join(self.temp_dir.name, "sudo_vendors")

        self._create_mock(
            "sudo",
            f"echo \"$*\" >> '{sudo_log}'\n"
            'while [[ "${1:-}" == -* ]]; do shift; done\n'
            'exec "$@"',
        )
        self._create_mock("apt-get", f"echo \"$*\" >> '{apt_log}'\nexit 0")
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "else\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_clinfo)

        res = self._run_bootstrap(
            extra_env={
                "BOOTSTRAP_SKIP_APT": "0",
                "OPENCL_VENDOR_DIR": vendor_dir,
            }
        )
        self.assertEqual(res.returncode, 0, f"Failed with: {res.stderr}\n{res.stdout}")

        self.assertTrue(os.path.isfile(apt_log), "apt-get mock was not invoked")
        with open(apt_log, "r", encoding="utf-8") as f:
            apt_invocations = f.read()
        self.assertIn("update -qq", apt_invocations)
        self.assertIn("ocl-icd-opencl-dev", apt_invocations)

        if os.geteuid() != 0:
            self.assertTrue(os.path.isfile(sudo_log), "mock sudo was not invoked")
            with open(sudo_log, "r", encoding="utf-8") as f:
                sudo_invocations = f.read()
            self.assertIn("-n true", sudo_invocations)
            self.assertIn("-n apt-get", sudo_invocations)

        icd_file = os.path.join(vendor_dir, "nvidia.icd")
        self.assertTrue(os.path.isfile(icd_file), f"Expected {icd_file} to exist")
        self.assertEqual(os.stat(icd_file).st_uid, os.geteuid())
        os.remove(icd_file)
        self.assertFalse(os.path.exists(icd_file))

    def _mock_heterogeneous_clinfo(self):
        return (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "  echo 'Platform #1: Portable Computing Language'\n"
            "  echo ' `-- Device #0: pthread-AMD EPYC 7B12'\n"
            "else\n"
            "  echo 'Platform Name: NVIDIA CUDA'\n"
            "  echo 'Device Name: Tesla T4'\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "  echo 'Platform Name: Portable Computing Language'\n"
            "  echo 'Device Name: pthread-AMD EPYC 7B12'\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_CPU'\n"
            "fi\n"
        )

    def test_cpu_opencl_install_opt_in_via_flag_and_env(self):
        """pocl-opencl-icd is installed only when --with-cpu-opencl or COLAB_ENABLE_CPU_OPENCL=1 is set."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        self._create_mock("clinfo", self._mock_heterogeneous_clinfo())

        for mode, args, extra_flag, expect_pocl in (
            ("default", [], {}, False),
            ("cli", ["--with-cpu-opencl"], {}, True),
            ("env", [], {"COLAB_ENABLE_CPU_OPENCL": "1"}, True),
        ):
            with self.subTest(mode=mode):
                apt_log = os.path.join(self.temp_dir.name, f"apt_{mode}.log")
                self._create_mock("apt-get", f"echo \"$*\" >> '{apt_log}'\nexit 0")
                env = {"BOOTSTRAP_SKIP_APT": "0", **extra_flag}
                res = self._run_bootstrap(args=args, extra_env=env)
                self.assertEqual(res.returncode, 0, f"{mode} failed: {res.stderr}\n{res.stdout}")
                with open(apt_log, "r", encoding="utf-8") as f:
                    apt_invocations = f.read()
                if expect_pocl:
                    self.assertIn("pocl-opencl-icd", apt_invocations)
                else:
                    self.assertNotIn("pocl-opencl-icd", apt_invocations)

    def test_cpu_opencl_fails_when_cpu_device_missing(self):
        """With --with-cpu-opencl or COLAB_ENABLE_CPU_OPENCL=1, fail if no OpenCL CPU device is detected."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_gpu_only_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "else\n"
            "  echo 'Platform Name: NVIDIA CUDA'\n"
            "  echo 'Device Name: Tesla T4'\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_GPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_gpu_only_clinfo)

        for mode, args, extra_flag in (
            ("cli", ["--with-cpu-opencl"], {}),
            ("env", [], {"COLAB_ENABLE_CPU_OPENCL": "1"}),
        ):
            with self.subTest(mode=mode):
                res = self._run_bootstrap(args=args, extra_env=extra_flag)
                self.assertNotEqual(res.returncode, 0, f"{mode} should fail when CPU OpenCL device is absent")
                output = (res.stderr + res.stdout).lower()
                self.assertIn("cpu", output)
                self.assertIn("pocl-opencl-icd", output)

    def test_cpu_opencl_still_rejects_cpu_only_runtime(self):
        """Even with --with-cpu-opencl or COLAB_ENABLE_CPU_OPENCL=1, reject CPU-only OpenCL."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_cpu_only_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: Portable Computing Language'\n"
            "  echo ' `-- Device #0: pthread-AMD EPYC 7B12'\n"
            "else\n"
            "  echo 'Platform Name: Portable Computing Language'\n"
            "  echo 'Device Name: pthread-AMD EPYC 7B12'\n"
            "  echo 'Device Type: CL_DEVICE_TYPE_CPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_cpu_only_clinfo)

        for mode, args, extra_flag in (
            ("cli", ["--with-cpu-opencl"], {}),
            ("env", [], {"COLAB_ENABLE_CPU_OPENCL": "1"}),
        ):
            with self.subTest(mode=mode):
                res = self._run_bootstrap(args=args, extra_env=extra_flag)
                self.assertNotEqual(res.returncode, 0, f"{mode} must still fail closed without physical GPU")
                output = (res.stderr + res.stdout).lower()
                self.assertIn("gpu", output)

    def test_cpu_opencl_succeeds_with_gpu_and_cpu_devices(self):
        """With --with-cpu-opencl or COLAB_ENABLE_CPU_OPENCL=1, GPU+CPU OpenCL succeeds."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        self._create_mock("clinfo", self._mock_heterogeneous_clinfo())

        for mode, args, extra_flag in (
            ("cli", ["--with-cpu-opencl"], {}),
            ("env", [], {"COLAB_ENABLE_CPU_OPENCL": "1"}),
        ):
            with self.subTest(mode=mode):
                res = self._run_bootstrap(args=args, extra_env=extra_flag)
                self.assertEqual(res.returncode, 0, f"{mode} failed: {res.stderr}\n{res.stdout}")
                self.assertIn("heterogeneous", res.stdout.lower())
                self.assertIn("gpu + cpu", res.stdout.lower())

    def test_cpu_opencl_detects_colonless_clinfo_output(self):
        """Real clinfo output omits colons in 'Device Type   CPU' and 'Device Type   GPU'."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        # Use non-pocl/non-pthread names so detection must succeed via the Device Type regex.
        mock_colonless_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "  echo 'Platform #1: OpenCL Host Runtime'\n"
            "  echo ' `-- Device #0: Host Processor'\n"
            "else\n"
            "  echo '  Platform Name                                   NVIDIA CUDA'\n"
            "  echo '  Device Name                                     Tesla T4'\n"
            "  echo '  Device Type                                     GPU'\n"
            "  echo '  Platform Name                                   OpenCL Host Runtime'\n"
            "  echo '  Device Name                                     Host Processor'\n"
            "  echo '  Device Type                                     CPU'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_colonless_clinfo)

        res = self._run_bootstrap(args=["--with-cpu-opencl"])
        self.assertEqual(res.returncode, 0, f"Colon-less clinfo failed: {res.stderr}\n{res.stdout}")
        self.assertIn("gpu + cpu", res.stdout.lower())

    def test_cpu_opencl_pocl_list_fallback(self):
        """Falls back to clinfo -l platform/device listing when Device Type line is omitted."""
        self._create_mock("nvidia-smi", "echo 'Tesla T4, 535.104.05, 15360 MiB'")
        mock_list_fallback_clinfo = (
            "if [[ \"${1:-}\" == \"-l\" ]]; then\n"
            "  echo 'Platform #0: NVIDIA CUDA'\n"
            "  echo ' `-- Device #0: Tesla T4'\n"
            "  echo 'Platform #1: Portable Computing Language'\n"
            "  echo ' `-- Device #0: pthread-AMD EPYC 7B12'\n"
            "else\n"
            "  echo 'Platform Name NVIDIA CUDA'\n"
            "  echo 'Device Name Tesla T4'\n"
            "fi\n"
        )
        self._create_mock("clinfo", mock_list_fallback_clinfo)

        res = self._run_bootstrap(args=["--with-cpu-opencl"])
        self.assertEqual(res.returncode, 0, f"clinfo -l fallback failed: {res.stderr}\n{res.stdout}")
        self.assertIn("gpu + cpu", res.stdout.lower())

    def test_help_and_unknown_flag(self):
        """--help prints usage including --with-cpu-opencl; unknown options fail."""
        help_res = self._run_bootstrap(args=["--help"])
        self.assertEqual(help_res.returncode, 0, f"--help failed: {help_res.stderr}")
        self.assertIn("--with-cpu-opencl", help_res.stdout)
        self.assertIn("COLAB_ENABLE_CPU_OPENCL", help_res.stdout)

        bad_res = self._run_bootstrap(args=["--unknown-flag"])
        self.assertNotEqual(bad_res.returncode, 0)
        self.assertIn("unknown option", (bad_res.stderr + bad_res.stdout).lower())


if __name__ == "__main__":
    unittest.main()
