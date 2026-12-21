"""CLI integration tests for tests/check_invariants.sh core-freeze guardrails."""

import glob
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHECK_INVARIANTS_PATH = os.path.join(ROOT_DIR, "tests", "check_invariants.sh")


def _load_core_freeze_base():
    """Read the canonical CORE_FREEZE_BASE SHA from tests/check_invariants.sh."""
    with open(CHECK_INVARIANTS_PATH, encoding="utf-8") as handle:
        script = handle.read()
    match = re.search(
        r'^CORE_FREEZE_BASE="\$\{HARMONY_CORE_FREEZE_BASE:-([0-9a-f]{40})\}"',
        script,
        re.M,
    )
    if not match:
        raise RuntimeError(
            "Default CORE_FREEZE_BASE assignment missing in tests/check_invariants.sh"
        )
    return match.group(1)


EXPECTED_CORE_FREEZE_BASE = _load_core_freeze_base()


class TestCheckInvariantsCli(unittest.TestCase):
    """Verify tests/check_invariants.sh baseline resolution and core-freeze enforcement."""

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
        shutil.copy2(CHECK_INVARIANTS_PATH, repo_check_script)
        os.chmod(repo_check_script, 0o755)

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
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("#!/usr/bin/env bash\nexit 0\n")
        os.chmod(path, 0o755)

    def _run_check_invariants(self, env_overrides=None):
        env = os.environ.copy()
        env.pop("HARMONY_CORE_FREEZE_BASE", None)
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            ["bash", "tests/check_invariants.sh"],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_default_env_resolves_master_baseline_and_passes(self):
        """Unset HARMONY_CORE_FREEZE_BASE resolves the master freeze baseline and passes."""
        result = self._run_check_invariants()
        self.assertEqual(
            result.returncode,
            0,
            f"Expected exit 0, got {result.returncode}.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertIn(
            f"PASS: include/harmony/ and src/ runtime core are 100% frozen against {EXPECTED_CORE_FREEZE_BASE}.",
            result.stdout,
        )

    def test_missing_baseline_override_fails_with_error(self):
        """Non-existent HARMONY_CORE_FREEZE_BASE fails with a missing-commit diagnostic."""
        result = self._run_check_invariants(
            {"HARMONY_CORE_FREEZE_BASE": "0000000000000000000000000000000000000000"}
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not found in git history", result.stderr)

    def test_modified_tracked_core_header_fails_with_default_baseline(self):
        """Modifying a file under include/harmony/ triggers core-freeze failure."""
        header_path = os.path.join(self.repo_dir, "include", "harmony", "types.hpp")
        with open(header_path, "a", encoding="utf-8") as handle:
            handle.write("\n// simulated core header modification\n")

        result = self._run_check_invariants()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Modifications detected in frozen runtime core", result.stderr)
        self.assertIn("include/harmony/types.hpp", result.stderr)

    def test_untracked_core_source_fails_with_default_baseline(self):
        """Adding an untracked file under src/ triggers core-freeze failure."""
        untracked_path = os.path.join(self.repo_dir, "src", "simulated_untracked.cpp")
        with open(untracked_path, "w", encoding="utf-8") as handle:
            handle.write("// simulated untracked core file\n")

        result = self._run_check_invariants()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Modifications detected in frozen runtime core", result.stderr)
        self.assertIn("simulated_untracked.cpp", result.stderr)

    def test_head_baseline_override_succeeds(self):
        """Explicit HARMONY_CORE_FREEZE_BASE=HEAD override remains supported."""
        result = self._run_check_invariants({"HARMONY_CORE_FREEZE_BASE": "HEAD"})
        self.assertEqual(
            result.returncode,
            0,
            f"Expected exit 0, got {result.returncode}.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertIn(
            "PASS: include/harmony/ and src/ runtime core are 100% frozen against HEAD.",
            result.stdout,
        )


if __name__ == "__main__":
    unittest.main()
