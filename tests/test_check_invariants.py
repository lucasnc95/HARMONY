"""CLI integration tests for tests/check_invariants.sh core-freeze guardrails."""

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHECK_INVARIANTS_PATH = os.path.join(ROOT_DIR, "tests", "check_invariants.sh")
CORE_FREEZE_CHECK_PATH = os.path.join(ROOT_DIR, "tests", "check_core_freeze.py")
CORE_FREEZE_MANIFEST_PATH = os.path.join(ROOT_DIR, "tests", "core_freeze_manifest.json")


class TestCoreFreezeManifest(unittest.TestCase):
    """Verify that core freeze checks depend on file contents, not Git ancestry."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.repo_dir = self.temp_dir.name

        for rel_path in ("include/harmony", "src"):
            shutil.copytree(
                os.path.join(ROOT_DIR, rel_path),
                os.path.join(self.repo_dir, rel_path),
            )

        tests_dir = os.path.join(self.repo_dir, "tests")
        os.makedirs(tests_dir)
        shutil.copy2(CORE_FREEZE_CHECK_PATH, tests_dir)
        shutil.copy2(CORE_FREEZE_MANIFEST_PATH, tests_dir)

        subprocess.run(["git", "init", "--quiet"], cwd=self.repo_dir, check=True)
        subprocess.run(
            ["git", "add", "include/harmony", "src"],
            cwd=self.repo_dir,
            check=True,
        )
        commit_env = os.environ.copy()
        commit_env.update(
            {
                "GIT_AUTHOR_NAME": "Core freeze test",
                "GIT_AUTHOR_EMAIL": "core-freeze-test@example.invalid",
                "GIT_COMMITTER_NAME": "Core freeze test",
                "GIT_COMMITTER_EMAIL": "core-freeze-test@example.invalid",
            }
        )
        subprocess.run(
            ["git", "commit", "--quiet", "-m", "Synthetic squashed baseline"],
            cwd=self.repo_dir,
            check=True,
            env=commit_env,
        )

    def _run_check(self):
        return subprocess.run(
            [sys.executable, os.path.join("tests", "check_core_freeze.py")],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
        )

    def test_squashed_history_passes_without_original_baseline_commit(self):
        result = self._run_check()
        self.assertEqual(
            result.returncode,
            0,
            f"Expected exit 0, got {result.returncode}.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertIn("matches the content manifest", result.stdout)

    def test_modified_core_file_fails_against_manifest(self):
        header_path = os.path.join(self.repo_dir, "include", "harmony", "types.hpp")
        with open(header_path, "a", encoding="utf-8") as handle:
            handle.write("\n// simulated core header modification\n")

        result = self._run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("include/harmony/types.hpp", result.stderr)

    def test_untracked_core_file_fails_against_manifest(self):
        untracked_path = os.path.join(self.repo_dir, "src", "simulated_untracked.cpp")
        with open(untracked_path, "w", encoding="utf-8") as handle:
            handle.write("// simulated untracked core file\n")

        result = self._run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("src/simulated_untracked.cpp", result.stderr)

    def test_missing_core_file_fails_against_manifest(self):
        header_path = os.path.join(self.repo_dir, "include", "harmony", "types.hpp")
        os.remove(header_path)

        result = self._run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("include/harmony/types.hpp", result.stderr)

    def test_line_endings_do_not_change_manifest(self):
        header_path = os.path.join(self.repo_dir, "include", "harmony", "types.hpp")
        with open(header_path, "rb") as handle:
            content = handle.read().replace(b"\r\n", b"\n")
        with open(header_path, "wb") as handle:
            handle.write(content.replace(b"\n", b"\r\n"))

        result = self._run_check()
        self.assertEqual(
            result.returncode,
            0,
            f"Expected exit 0, got {result.returncode}.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

class TestCheckInvariantsCli(unittest.TestCase):
    """Verify tests/check_invariants.sh uses the content-manifest guard."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.repo_dir = os.path.join(self.temp_dir.name, "repo")
        subprocess.run(
            ["git", "clone", "--shared", ROOT_DIR, self.repo_dir],
            check=True,
            capture_output=True,
            text=True,
        )

        # Copy the live script under test so working-tree changes are exercised.
        repo_check_script = os.path.join(self.repo_dir, "tests", "check_invariants.sh")
        with open(CHECK_INVARIANTS_PATH, encoding="utf-8") as handle:
            script_text = handle.read()
        with open(repo_check_script, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(script_text)
        os.chmod(repo_check_script, 0o755)
        shutil.copy2(CORE_FREEZE_CHECK_PATH, os.path.join(self.repo_dir, "tests"))
        shutil.copy2(CORE_FREEZE_MANIFEST_PATH, os.path.join(self.repo_dir, "tests"))

        # Stub out C++ builds, C++ tests, and prebuilt benchmark runs inside the
        # isolated clone so CLI tests focus on git core-freeze and glossary checks.
        for rel_path in (
            "build.sh",
            os.path.join("tests", "run_tests.sh"),
            os.path.join("tests", "test_compare_prebuilt.sh"),
        ):
            self._write_executable_stub(os.path.join(self.repo_dir, rel_path))

        # Remove all cloned Python test files (including this file when committed)
        # to avoid recursive invocation of check_invariants.sh inside unittest.
        for py_test in glob.glob(os.path.join(self.repo_dir, "tests", "test_*.py")):
            os.remove(py_test)

        stub_test_path = os.path.join(self.repo_dir, "tests", "test_stub.py")
        with open(stub_test_path, "w", encoding="utf-8") as handle:
            handle.write(
                "import unittest\n\n\n"
                "class TestStub(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertTrue(True)\n"
            )

    @staticmethod
    def _write_executable_stub(path: str):
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("#!/usr/bin/env bash\nexit 0\n")
        os.chmod(path, 0o755)

    def _run_check_invariants(self, env_overrides=None):
        env = os.environ.copy()
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            ["bash", "tests/check_invariants.sh"],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_default_manifest_matches_and_passes(self):
        result = self._run_check_invariants()
        self.assertEqual(
            result.returncode,
            0,
            f"Expected exit 0, got {result.returncode}.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertIn(
            "PASS: Runtime core matches the content manifest",
            result.stdout,
        )

    def test_modified_tracked_core_header_fails_against_manifest(self):
        """Modifying a file under include/harmony/ triggers core-freeze failure."""
        header_path = os.path.join(self.repo_dir, "include", "harmony", "types.hpp")
        with open(header_path, "a", encoding="utf-8") as handle:
            handle.write("\n// simulated core header modification\n")

        result = self._run_check_invariants()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Frozen runtime core differs from", result.stderr)
        self.assertIn("include/harmony/types.hpp", result.stderr)

    def test_untracked_core_source_fails_against_manifest(self):
        """Adding an untracked file under src/ triggers core-freeze failure."""
        untracked_path = os.path.join(self.repo_dir, "src", "simulated_untracked.cpp")
        with open(untracked_path, "w", encoding="utf-8") as handle:
            handle.write("// simulated untracked core file\n")

        result = self._run_check_invariants()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Frozen runtime core differs from", result.stderr)
        self.assertIn("simulated_untracked.cpp", result.stderr)

    def test_unavailable_legacy_commit_override_does_not_break_manifest(self):
        result = self._run_check_invariants(
            {"HARMONY_CORE_FREEZE_BASE": "0000000000000000000000000000000000000000"}
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Expected exit 0, got {result.returncode}.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
