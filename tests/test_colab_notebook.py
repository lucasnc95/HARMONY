"""Unit tests for colab/harmony_colab.ipynb Pre-Cluster Validation notebook.

Enforces nbformat v4 structure, metadata accelerator configuration, refactored
harmony build/CLI references, cell execution sequence, operational boundaries,
and GLOSSARY.md domain terminology compliance.
"""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOTEBOOK_PATH = os.path.join(REPO_ROOT, "colab", "harmony_colab.ipynb")


class TestColabNotebook(unittest.TestCase):
    """Test suite for the Google Colab Pre-Cluster Validation interactive notebook."""

    @classmethod
    def setUpClass(cls):
        cls.notebook_exists = os.path.isfile(NOTEBOOK_PATH)
        cls.notebook_data = None
        if cls.notebook_exists:
            with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
                cls.notebook_data = json.load(f)

    def _get_cell_source(self, cell):
        source = cell.get("source", "")
        if isinstance(source, list):
            return "".join(source)
        return str(source)

    def test_notebook_file_exists(self):
        """colab/harmony_colab.ipynb must exist in the repository."""
        self.assertTrue(
            os.path.isfile(NOTEBOOK_PATH),
            f"Expected notebook file at {NOTEBOOK_PATH} does not exist.",
        )

    def test_notebook_valid_json_and_nbformat_version(self):
        """Notebook must be valid JSON conforming to nbformat v4 with nbformat_minor >= 2."""
        self.assertIsNotNone(self.notebook_data, "Failed to parse notebook as JSON")
        self.assertEqual(self.notebook_data.get("nbformat"), 4)
        self.assertGreaterEqual(self.notebook_data.get("nbformat_minor", 0), 2)

    def test_notebook_metadata(self):
        """Notebook metadata must specify GPU accelerator hints and python language info."""
        self.assertIsNotNone(self.notebook_data)
        metadata = self.notebook_data.get("metadata", {})
        self.assertIsInstance(metadata, dict)
        accelerator = metadata.get("accelerator")
        colab_meta = metadata.get("colab", {})
        self.assertTrue(accelerator == "GPU" or colab_meta.get("gpuType") is not None)
        language_info = metadata.get("language_info", {})
        self.assertEqual(language_info.get("name", "").lower(), "python")

    def test_cells_structure(self):
        """Notebook must have non-empty cells list with valid cell types."""
        self.assertIsNotNone(self.notebook_data)
        cells = self.notebook_data.get("cells", [])
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 5)
        for idx, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), ["markdown", "code"], f"Invalid cell {idx}")
            self.assertIn("source", cell)

    def test_gpu_environment_check_cell(self):
        """Must contain code cell executing nvidia-smi and clinfo."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        self.assertTrue(any("nvidia-smi" in src and "clinfo" in src for src in code_cells))

    def test_git_clone_checkout_cell(self):
        """Must contain code cell cloning lucasnc95/HARMONY on master with configurable BRANCH_OR_TAG and COMMIT_SHA."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        found = any(
            re.search(r'REPO_URL\s*=\s*["\']https://github\.com/lucasnc95/HARMONY(?:\.git)?["\']', src)
            and re.search(r'BRANCH_OR_TAG\s*=\s*["\']master["\']', src)
            and "COMMIT_SHA" in src
            for src in code_cells
        )
        self.assertTrue(found)

    def test_ingestion_cell_has_param_forms_shallow_clone_and_incremental_checkout(self):
        """Ingestion cell must expose #@param forms, shallow clone, PR ref handling, and incremental fetch."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        matching = [src for src in code_cells if "REPO_URL" in src and "BRANCH_OR_TAG" in src]
        self.assertTrue(matching, "Repository ingestion cell must define REPO_URL and BRANCH_OR_TAG")
        src = matching[0]

        for var_name in ("REPO_URL", "BRANCH_OR_TAG", "COMMIT_SHA", "PR_NUMBER"):
            self.assertRegex(
                src,
                rf'{var_name}\s*=.*#@param',
                f"Ingestion cell must define #@param form input for {var_name}",
            )

        self.assertIn("refs/pull/", src, "Ingestion cell must support PR ref refs/pull/<id>/head")
        self.assertNotRegex(
            src,
            r'rm\s+-rf\s+HARMONY',
            "Ingestion cell must not unconditionally delete and re-clone existing HARMONY directory",
        )

        # Behavioral verification against a temporary bare git repository
        with tempfile.TemporaryDirectory() as tmpdir:
            remote_repo = os.path.join(tmpdir, "remote.git")
            work_repo = os.path.join(tmpdir, "work")
            target_repo = os.path.join(tmpdir, "HARMONY")

            subprocess.run(["git", "init", "--bare", remote_repo], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "clone", remote_repo, work_repo], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            with open(os.path.join(work_repo, "README.md"), "w", encoding="utf-8") as f:
                f.write("v1\n")
            subprocess.run(["git", "-C", work_repo, "add", "README.md"], check=True)
            subprocess.run(["git", "-C", work_repo, "commit", "-m", "c1"], check=True, env=env, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "-C", work_repo, "branch", "-M", "master"], check=True)
            c1_sha = subprocess.check_output(["git", "-C", work_repo, "rev-parse", "HEAD"], text=True).strip()

            with open(os.path.join(work_repo, "README.md"), "w", encoding="utf-8") as f:
                f.write("v2\n")
            subprocess.run(["git", "-C", work_repo, "commit", "-am", "c2"], check=True, env=env, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "-C", work_repo, "push", "origin", "master"], check=True, stderr=subprocess.DEVNULL)
            c2_sha = subprocess.check_output(["git", "-C", work_repo, "rev-parse", "HEAD"], text=True).strip()

            # Create a PR branch and push to refs/pull/21/head
            subprocess.run(["git", "-C", work_repo, "checkout", "-b", "pr-branch"], check=True, stderr=subprocess.DEVNULL)
            with open(os.path.join(work_repo, "README.md"), "w", encoding="utf-8") as f:
                f.write("pr21\n")
            subprocess.run(["git", "-C", work_repo, "commit", "-am", "pr21"], check=True, env=env, stdout=subprocess.DEVNULL)
            pr_sha = subprocess.check_output(["git", "-C", work_repo, "rev-parse", "HEAD"], text=True).strip()
            subprocess.run(["git", "-C", work_repo, "push", "origin", "HEAD:refs/pull/21/head"], check=True, stderr=subprocess.DEVNULL)

            def run_cell(repo_url, branch_or_tag, commit_sha, pr_number):
                patched = src.replace('"/content/HARMONY"', repr(target_repo))
                patched = re.sub(r'^%cd\s+.*$', 'os.chdir(REPO_DIR)', patched, flags=re.MULTILINE)
                patched = re.sub(r'^REPO_URL\s*=.*$', f'REPO_URL = {repo_url!r}', patched, flags=re.MULTILINE)
                patched = re.sub(r'^BRANCH_OR_TAG\s*=.*$', f'BRANCH_OR_TAG = {branch_or_tag!r}', patched, flags=re.MULTILINE)
                patched = re.sub(r'^COMMIT_SHA\s*=.*$', f'COMMIT_SHA = {commit_sha!r}', patched, flags=re.MULTILINE)
                patched = re.sub(r'^PR_NUMBER\s*=.*$', f'PR_NUMBER = {pr_number!r}', patched, flags=re.MULTILINE)
                buf = io.StringIO()
                orig_cwd = os.getcwd()
                try:
                    with contextlib.redirect_stdout(buf):
                        exec(compile(patched, "<ingestion_cell>", "exec"), {})
                finally:
                    os.chdir(orig_cwd)
                return buf.getvalue()

            remote_url = f"file://{remote_repo}"

            # 1) Initial shallow clone on master
            out1 = run_cell(remote_url, "master", "", "")
            self.assertTrue(os.path.isfile(os.path.join(target_repo, ".git", "shallow")))
            head_sha = subprocess.check_output(["git", "-C", target_repo, "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(head_sha, c2_sha)
            self.assertIn(c2_sha[:7], out1, "Ingestion cell must print checked-out commit line to sys.stdout")

            # Plant sentinel file to verify existing repo is updated incrementally, not deleted
            sentinel = os.path.join(target_repo, ".keep_sentinel")
            with open(sentinel, "w", encoding="utf-8") as f:
                f.write("keep")

            # 2) Incremental checkout of PR ref refs/pull/21/head
            out2 = run_cell(remote_url, "master", "", "21")
            self.assertTrue(os.path.exists(sentinel), "Existing repo directory must not be wiped on re-run")
            head_sha = subprocess.check_output(["git", "-C", target_repo, "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(head_sha, pr_sha)
            self.assertIn(pr_sha[:7], out2)

            # 3) Incremental checkout of an older commit SHA (requires fetch/unshallow)
            out3 = run_cell(remote_url, "master", c1_sha, "")
            self.assertTrue(os.path.exists(sentinel))
            head_sha = subprocess.check_output(["git", "-C", target_repo, "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(head_sha, c1_sha)
            self.assertIn(c1_sha[:7], out3)

    def test_no_stale_fork_or_branch_references_in_notebook(self):
        """Notebook cells and metadata must not reference the deleted fork or stale migration branch."""
        self.assertIsNotNone(self.notebook_data)
        stale_terms = (
            "lispz" + "1610",
            "feature/migrate-to-" + "upstream-harmony",
        )
        serialized = json.dumps(self.notebook_data)
        for term in stale_terms:
            self.assertNotIn(term, serialized, f"Stale reference '{term}' found in notebook")

    def test_bootstrap_invocation_cell(self):
        """Must contain code cell executing colab/bootstrap.sh."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        self.assertTrue(any("colab/bootstrap.sh" in src for src in code_cells))

    def test_build_invocation_cell(self):
        """Must contain code cell executing colab/build.sh."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        self.assertTrue(any("colab/build.sh" in src for src in code_cells))

    def test_run_validation_invocation_cell(self):
        """Must contain code cell executing colab/run_validation.sh."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        self.assertTrue(any("colab/run_validation.sh" in src for src in code_cells))

    def test_validation_runner_cell_has_param_forms_and_forwards_cli_flags(self):
        """Validation runner cell must define #@param inputs and forward CLI flags to run_validation.sh."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        matching = [src for src in code_cells if "colab/run_validation.sh" in src]
        self.assertTrue(matching, "Validation runner cell must invoke colab/run_validation.sh")
        src = matching[0]

        for var_name in ("N", "ITERATIONS", "BALANCE_INTERVAL", "DEVICE"):
            self.assertRegex(
                src,
                rf'{var_name}\s*=.*#@param',
                f"Validation runner cell must define #@param form input for {var_name}",
            )

        def run_validation_cell(n_val, iterations_val, balance_interval_val, device_val, returncode=0, lines=None):
            patched = re.sub(r'^%cd\s+.*$', 'pass', src, flags=re.MULTILINE)
            patched = re.sub(r'^N\s*=.*$', f'N = {n_val!r}', patched, flags=re.MULTILINE)
            patched = re.sub(r'^ITERATIONS\s*=.*$', f'ITERATIONS = {iterations_val!r}', patched, flags=re.MULTILINE)
            patched = re.sub(
                r'^BALANCE_INTERVAL\s*=.*$',
                f'BALANCE_INTERVAL = {balance_interval_val!r}',
                patched,
                flags=re.MULTILINE,
            )
            patched = re.sub(r'^DEVICE\s*=.*$', f'DEVICE = {device_val!r}', patched, flags=re.MULTILINE)
            recorded_cmds = []
            sample_lines = ["Phase 1: PASS\n", "Phase 2: PASS\n"] if lines is None else lines

            class FakePopen:
                def __init__(self, cmd, **kwargs):
                    recorded_cmds.append((cmd, kwargs))
                    self.stdout = iter(sample_lines)
                    self.returncode = returncode

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                def wait(self):
                    return self.returncode

            buf = io.StringIO()
            with mock.patch("subprocess.Popen", side_effect=FakePopen):
                with contextlib.redirect_stdout(buf):
                    exec(compile(patched, "<validation_cell>", "exec"), {})
            return recorded_cmds, buf.getvalue()

        cmds_default, out_default = run_validation_cell(25000, 10, 2, "")
        self.assertEqual(len(cmds_default), 1)
        cmd0, kwargs0 = cmds_default[0]
        self.assertIn("colab/run_validation.sh", cmd0)
        self.assertEqual(cmd0[cmd0.index("--n") + 1], "25000")
        self.assertEqual(cmd0[cmd0.index("--iterations") + 1], "10")
        self.assertEqual(cmd0[cmd0.index("--balance-interval") + 1], "2")
        self.assertNotIn("--device", cmd0)
        self.assertEqual(kwargs0.get("stdout"), subprocess.PIPE)
        self.assertEqual(kwargs0.get("stderr"), subprocess.STDOUT)
        self.assertIn("Phase 1: PASS", out_default)
        self.assertIn("Phase 2: PASS", out_default)

        cmds_gpu, _ = run_validation_cell(50000, 20, 5, "gpu")
        self.assertEqual(len(cmds_gpu), 1)
        cmd1, _ = cmds_gpu[0]
        self.assertEqual(cmd1[cmd1.index("--device") + 1], "gpu")

        self.assertRegex(src, r'ENABLE_TELEMETRY\s*=.*#@param')
        self.assertIn("--telemetry", cmd0)

        def run_validation_cell_with_tel(enable_tel):
            patched = re.sub(r'^%cd\s+.*$', 'pass', src, flags=re.MULTILINE)
            patched = re.sub(r'^ENABLE_TELEMETRY\s*=.*$', f'ENABLE_TELEMETRY = {enable_tel!r}', patched, flags=re.MULTILINE)
            recorded = []

            class FakePopen:
                def __init__(self, cmd, **kwargs):
                    recorded.append(cmd)
                    self.stdout = iter(["OK\n"])
                    self.returncode = 0

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                def wait(self):
                    return self.returncode

            with mock.patch("subprocess.Popen", side_effect=FakePopen):
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(patched, "<validation_cell_tel>", "exec"), {})
            return recorded[0]

        cmd_tel_off = run_validation_cell_with_tel(False)
        self.assertIn("--no-telemetry", cmd_tel_off)
        self.assertNotIn("--telemetry", cmd_tel_off)

        with self.assertRaises(subprocess.CalledProcessError):
            run_validation_cell(50000, 20, 5, "", returncode=1, lines=["Phase 2: FAIL\n"])

    def test_extended_benchmark_cell_uses_refactored_binaries_and_cli(self):
        """Must contain optional cell referencing ./bin/kneighbor, ./bin/leanmd, and harmony CLI flags."""
        self.assertIsNotNone(self.notebook_data)
        code_cells = [
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "code"
        ]
        matching = [
            src for src in code_cells
            if "./bin/kneighbor" in src and "./bin/leanmd" in src
        ]
        self.assertTrue(matching, "Extended benchmark cell must reference ./bin/kneighbor and ./bin/leanmd")
        src = matching[0]
        self.assertIn("--iterations", src)
        self.assertIn("--balance-interval", src)
        self.assertIn("--balance-algo", src)
        self.assertNotIn(".out", src)
        self.assertNotIn("--steps", src)
        self.assertRegex(src, r'ENABLE_TELEMETRY\s*=.*#@param')
        self.assertIn("telemetry_probe.sh", src)

        # Verify distinct # Step N: labels across all code cells and all 9 Phase 1 tests in markdown
        step_numbers = []
        for c_src in code_cells:
            m = re.match(r'^#\s*Step\s+(\d+):', c_src.strip())
            if m:
                step_numbers.append(int(m.group(1)))
        self.assertEqual(len(step_numbers), len(set(step_numbers)), f"Duplicate # Step N: labels found: {step_numbers}")
        self.assertIn(7, step_numbers)

        all_markdown = "\n".join(
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "markdown"
        )
        for p1_test in (
            "test_topo_metrics",
            "test_algorithms",
            "test_numa_cost",
            "test_contention_power",
            "test_hierarchical",
            "test_0_elements",
            "test_benchmarks",
            "test_hierarchical_1gpu",
            "test_runtime_simulated",
        ):
            self.assertIn(p1_test, all_markdown, f"Phase 1 markdown missing {p1_test}")

        # Exercise Extended Validation Run telemetry toggle and cleanup offline
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "benchmarks"), exist_ok=True)
            with open(os.path.join(tmpdir, "benchmarks", "telemetry_probe.sh"), "w", encoding="utf-8") as f:
                f.write("#!/usr/bin/env bash\necho ok\n")
            os.makedirs(os.path.join(tmpdir, "runs", "colab_20261218_120000"), exist_ok=True)

            def exec_extended(enable_tel, fail_second=False, killed_out=None):
                patched = src.replace('"/content/HARMONY"', repr(tmpdir))
                patched = re.sub(r'^%cd\s+.*$', 'os.chdir(REPO_DIR)', patched, flags=re.MULTILINE)
                patched = re.sub(r'^ENABLE_TELEMETRY\s*=.*$', f'ENABLE_TELEMETRY = {enable_tel!r}', patched, flags=re.MULTILINE)
                spawned = []
                killed = killed_out if killed_out is not None else []

                class FakeProc:
                    def __init__(self, cmd, **kwargs):
                        self.cmd = cmd
                        self.pid = 42000 + len(spawned)
                        self.stdout = iter(["OK\n"])
                        self.returncode = 1 if (fail_second and len(spawned) == 2) else 0
                        spawned.append((cmd, kwargs))

                    def __enter__(self):
                        return self

                    def __exit__(self, exc_type, exc, tb):
                        return False

                    def wait(self, timeout=None):
                        return self.returncode

                orig_cwd = os.getcwd()
                try:
                    with mock.patch("subprocess.Popen", side_effect=FakeProc):
                        with mock.patch("os.killpg", side_effect=lambda pid, sig: killed.append((pid, sig))):
                            with contextlib.redirect_stdout(io.StringIO()):
                                exec(compile(patched, "<extended_cell>", "exec"), {})
                finally:
                    os.chdir(orig_cwd)
                return spawned, killed

            spawned_on, killed_on = exec_extended(True, fail_second=False)
            self.assertEqual(len(spawned_on), 5)  # 1 telemetry sampler + 4 benchmark runs
            self.assertTrue(spawned_on[0][1].get("start_new_session"))
            self.assertEqual(len(killed_on), 1)

            spawned_off, killed_off = exec_extended(False, fail_second=False)
            self.assertEqual(len(spawned_off), 4)
            self.assertEqual(killed_off, [])

            killed_on_fail = []
            with self.assertRaises(subprocess.CalledProcessError):
                exec_extended(True, fail_second=True, killed_out=killed_on_fail)
            self.assertEqual(len(killed_on_fail), 1)

    def test_cell_sequence_order(self):
        """Cells must appear in logical workflow order: check -> clone -> bootstrap -> build -> validate -> extended."""
        self.assertIsNotNone(self.notebook_data)
        cells = self.notebook_data.get("cells", [])

        gpu_idx = clone_idx = bootstrap_idx = build_idx = validate_idx = extended_idx = -1
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            src = self._get_cell_source(cell)
            if ("nvidia-smi" in src or "clinfo" in src) and gpu_idx == -1:
                gpu_idx = idx
            if ("HARMONY.git" in src or "BRANCH_OR_TAG" in src) and clone_idx == -1:
                clone_idx = idx
            if "colab/bootstrap.sh" in src and bootstrap_idx == -1:
                bootstrap_idx = idx
            if "colab/build.sh" in src and build_idx == -1:
                build_idx = idx
            if "colab/run_validation.sh" in src and validate_idx == -1:
                validate_idx = idx
            if ("./bin/kneighbor" in src and "./bin/leanmd" in src) and idx > validate_idx:
                extended_idx = idx

        self.assertGreater(gpu_idx, -1)
        self.assertGreater(clone_idx, gpu_idx)
        self.assertGreater(bootstrap_idx, clone_idx)
        self.assertGreater(build_idx, bootstrap_idx)
        self.assertGreater(validate_idx, build_idx)
        self.assertGreater(extended_idx, validate_idx)

    def test_markdown_explains_pre_cluster_validation_boundaries_and_layout(self):
        """Markdown cells must explain Pre-Cluster Validation, operational boundaries, and refactored layout."""
        self.assertIsNotNone(self.notebook_data)
        all_markdown = "\n".join(
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "markdown"
        )
        self.assertIn("Pre-Cluster Validation", all_markdown)
        self.assertIn("Runtime", all_markdown)
        self.assertIn("Change runtime type", all_markdown)
        self.assertIn("./build.sh", all_markdown)
        self.assertIn("tests/bin/", all_markdown)
        self.assertIn("bin/", all_markdown)
        self.assertTrue("does not replace" in all_markdown.lower() or "cannot substitute" in all_markdown.lower())
        self.assertNotIn("build/colab", all_markdown)
        self.assertNotIn("dcl/", all_markdown)

    def test_markdown_domain_glossary_compliance(self):
        """Markdown cells must avoid prohibited GLOSSARY.md synonyms."""
        self.assertIsNotNone(self.notebook_data)
        all_markdown = "\n".join(
            self._get_cell_source(c)
            for c in self.notebook_data.get("cells", [])
            if c.get("cell_type") == "markdown"
        ).lower()

        prohibited = [
            "cloud cluster",
            "colab benchmark",
            "production run",
            "orchestrator",
            "orchestration",
            "legacy log",
            "old run",
        ]
        for term in prohibited:
            self.assertNotIn(term, all_markdown, f"Prohibited term '{term}' found in notebook")

    def test_hardware_profile_summary_cell_inspects_outputs_and_preserves_adr0002(self):
        """Notebook must include a cell inspecting topo_probe JSON and migration_profiler summary while preserving ADR-0002."""
        self.assertIsNotNone(self.notebook_data)
        cells = self.notebook_data.get("cells", [])
        code_indices = [
            idx for idx, c in enumerate(cells)
            if c.get("cell_type") == "code"
            and "topo_probe_measured.json" in self._get_cell_source(c)
            and "migration_profile.txt" in self._get_cell_source(c)
        ]
        self.assertTrue(
            code_indices,
            "Notebook must contain a code cell inspecting topo_probe_measured.json and migration_profile.txt",
        )
        profile_idx = code_indices[0]
        src = self._get_cell_source(cells[profile_idx])

        validate_idx = next(
            idx for idx, c in enumerate(cells)
            if c.get("cell_type") == "code" and "colab/run_validation.sh" in self._get_cell_source(c)
        )
        extended_idx = next(
            idx for idx, c in enumerate(cells)
            if c.get("cell_type") == "code"
            and "./bin/kneighbor" in self._get_cell_source(c)
            and "./bin/leanmd" in self._get_cell_source(c)
        )
        self.assertGreater(profile_idx, validate_idx)
        self.assertLess(profile_idx, extended_idx)

        with tempfile.TemporaryDirectory() as tmpdir:
            runs_root = os.path.join(tmpdir, "runs")
            run_dir = os.path.join(runs_root, "colab_20261218_120000")
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "colab_status.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "status": "PASS",
                        "phases": {
                            "hardware_profiling": {
                                "status": "PASS",
                                "topo_probe_measured": "PASS",
                                "migration_profiler": "PASS",
                            }
                        },
                    },
                    f,
                )
            with open(os.path.join(run_dir, "topo_probe_measured.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "synthetic": False,
                        "pcie_latency_ns": [1234.5, 1240.0],
                        "pcie_bandwidth_gbps": [14.2, 14.1],
                        "mpi_latency_ns": [0.0, 420.0, 420.0, 0.0],
                        "mpi_bandwidth_gbps": [0.0, 9.4, 9.4, 0.0],
                    },
                    f,
                )
            with open(os.path.join(run_dir, "migration_profile.txt"), "w", encoding="utf-8") as f:
                f.write("Max_Volume_Bytes\tm_TempoPorByte\tb_Latencia\n4096\t1.5e-09\t2.0e-05\n")

            patched = src.replace('"/content/HARMONY/runs"', repr(runs_root))
            patched = re.sub(r'^%cd\s+.*$', 'pass', patched, flags=re.MULTILINE)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(patched, "<hardware_profile_cell>", "exec"), {})
            out = buf.getvalue()

        self.assertIn("1234.5", out)
        self.assertIn("14.2", out)
        self.assertIn("420.0", out)
        self.assertIn("Max_Volume_Bytes", out)
        self.assertIn("4096", out)
        self.assertIn("ADR-0002", out)
        self.assertTrue("cannot substitute" in out.lower() or "does not replace" in out.lower())

        # Missing topo_probe_measured.json & migration_profile.txt (e.g. --examples-only) must not raise FileNotFoundError
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_root = os.path.join(tmpdir, "runs")
            run_dir = os.path.join(runs_root, "colab_20261218_130000")
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "colab_status.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "PASS", "phases": {"hardware_profiling": {"status": "SKIPPED"}}}, f)
            patched = src.replace('"/content/HARMONY/runs"', repr(runs_root))
            patched = re.sub(r'^%cd\s+.*$', 'pass', patched, flags=re.MULTILINE)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(patched, "<hardware_profile_cell_missing>", "exec"), {})
            missing_out = buf.getvalue()
        self.assertIn("SKIPPED", missing_out)
        self.assertIn("ADR-0002", missing_out)

    def test_scientific_examples_section_param_toggle_and_invocation(self):
        """Notebook must expose an #@param toggle/section for scientific examples respecting ADR-0002."""
        self.assertIsNotNone(self.notebook_data)
        cells = self.notebook_data.get("cells", [])
        code_cells = [
            (idx, self._get_cell_source(c))
            for idx, c in enumerate(cells)
            if c.get("cell_type") == "code"
        ]
        validate_indices = [idx for idx, src in code_cells if "colab/run_validation.sh" in src]
        self.assertTrue(validate_indices)
        validate_idx = validate_indices[0]

        example_cells = [
            (idx, src) for idx, src in code_cells
            if "RUN_EXAMPLES" in src and "--examples-only" in src
        ]
        self.assertTrue(example_cells, "Notebook must define a scientific examples cell with RUN_EXAMPLES and --examples-only")
        ex_idx, src = example_cells[0]
        self.assertGreater(ex_idx, validate_idx, "Scientific examples cell must follow the core validation cell")

        for var_name in ("RUN_EXAMPLES", "EXAMPLES_RANKS", "EXAMPLES_DEVICE"):
            self.assertRegex(
                src,
                rf'{var_name}\s*=.*#@param',
                f"Scientific examples cell must define #@param form input for {var_name}",
            )
        self.assertIn("colab/build.sh", src)
        self.assertIn("--examples", src)
        self.assertIn("colab/run_validation.sh", src)

        all_markdown = "\n".join(
            self._get_cell_source(c)
            for c in cells
            if c.get("cell_type") == "markdown"
        )
        for expected_doc in ("quickstart_stencil1d", "his_snapshots", "cardiac_snapshots", ".vtk"):
            self.assertIn(expected_doc, all_markdown)

        def run_examples_cell(run_examples_val, ranks_val, device_val, returncode=0, with_existing_run=True):
            with tempfile.TemporaryDirectory() as tmpdir:
                runs_root = os.path.join(tmpdir, "runs")
                if with_existing_run:
                    os.makedirs(os.path.join(runs_root, "colab_20261218_120000"), exist_ok=True)
                patched = src.replace('"/content/HARMONY"', repr(tmpdir))
                patched = re.sub(r'^%cd\s+.*$', 'os.chdir(REPO_DIR)', patched, flags=re.MULTILINE)
                patched = re.sub(r'^RUN_EXAMPLES\s*=.*$', f'RUN_EXAMPLES = {run_examples_val!r}', patched, flags=re.MULTILINE)
                patched = re.sub(r'^EXAMPLES_RANKS\s*=.*$', f'EXAMPLES_RANKS = {ranks_val!r}', patched, flags=re.MULTILINE)
                patched = re.sub(r'^EXAMPLES_DEVICE\s*=.*$', f'EXAMPLES_DEVICE = {device_val!r}', patched, flags=re.MULTILINE)

                recorded_cmds = []

                class FakePopen:
                    def __init__(self, cmd, **kwargs):
                        recorded_cmds.append(cmd)
                        self.stdout = iter(["OK\n"])
                        self.returncode = returncode

                    def __enter__(self):
                        return self

                    def __exit__(self, exc_type, exc, tb):
                        return False

                    def wait(self):
                        return self.returncode

                buf = io.StringIO()
                orig_cwd = os.getcwd()
                try:
                    with mock.patch("subprocess.Popen", side_effect=FakePopen):
                        with contextlib.redirect_stdout(buf):
                            exec(compile(patched, "<examples_cell>", "exec"), {})
                finally:
                    os.chdir(orig_cwd)
                return recorded_cmds, buf.getvalue(), runs_root

        cmds_skip, out_skip, _ = run_examples_cell(False, 2, "")
        self.assertEqual(cmds_skip, [], "Must not invoke build/validation when RUN_EXAMPLES is False")
        self.assertIn("skipped", out_skip.lower())

        cmds_run, _, runs_root = run_examples_cell(True, 2, "gpu", with_existing_run=True)
        self.assertEqual(len(cmds_run), 2)
        self.assertIn("colab/build.sh", cmds_run[0])
        self.assertIn("--examples", cmds_run[0])
        val_cmd = cmds_run[1]
        self.assertIn("colab/run_validation.sh", val_cmd)
        self.assertIn("--examples-only", val_cmd)
        self.assertEqual(val_cmd[val_cmd.index("--examples-ranks") + 1], "2")
        self.assertEqual(val_cmd[val_cmd.index("--device") + 1], "gpu")
        self.assertEqual(val_cmd[val_cmd.index("--runs-dir") + 1], os.path.join(runs_root, "colab_20261218_120000"))

        with self.assertRaises(subprocess.CalledProcessError):
            run_examples_cell(True, 2, "", returncode=1)

    def test_visualization_cells_present_ordered_and_adr0002_compliant(self):
        """Notebook must include visualization cells after validation/extended execution with ADR-0002 boundaries."""
        self.assertIsNotNone(self.notebook_data)
        cells = self.notebook_data.get("cells", [])
        code_cells = [
            (idx, self._get_cell_source(c))
            for idx, c in enumerate(cells)
            if c.get("cell_type") == "code"
        ]

        validate_idx = next(idx for idx, src in code_cells if "colab/run_validation.sh" in src)
        extended_idx = next(
            idx for idx, src in code_cells
            if "./bin/kneighbor" in src and "./bin/leanmd" in src
        )

        bench_viz = [
            (idx, src) for idx, src in code_cells
            if "summarize_phase3_benchmarks" in src and "erad" in src and "hwtopolb" in src
        ]
        tel_viz = [
            (idx, src) for idx, src in code_cells
            if "summarize_telemetry" in src and "clocks_throttle_reasons.active" in src
        ]
        hw_viz = [
            (idx, src) for idx, src in code_cells
            if "summarize_hardware_profile" in src and "topo_probe" in src and "migration_profile" in src
        ]
        vtk_viz = [
            (idx, src) for idx, src in code_cells
            if "summarize_vtk_snapshots" in src and "his" in src and "cardiac" in src
        ]

        self.assertTrue(bench_viz, "Missing Phase 3 benchmark visualization cell")
        self.assertTrue(tel_viz, "Missing GPU telemetry visualization cell")
        self.assertTrue(hw_viz, "Missing hardware/migration profile visualization cell")
        self.assertTrue(vtk_viz, "Missing VTK snapshot 2D spatial slice visualization cell")

        for label, matches in (
            ("benchmark_viz", bench_viz),
            ("telemetry_viz", tel_viz),
            ("hardware_viz", hw_viz),
            ("vtk_viz", vtk_viz),
        ):
            idx, src = matches[0]
            self.assertGreater(idx, validate_idx, f"{label} must appear after validation cell")
            self.assertGreater(idx, extended_idx, f"{label} must appear after extended execution cell")
            self.assertIn("ADR-0002", src, f"{label} must include explicit ADR-0002 boundary notice")

    def test_visualization_cells_execute_offline_and_handle_absent_artifacts(self):
        """Visualization cells must handle both populated and partial/empty RUNS_DIR without failing."""
        self.assertIsNotNone(self.notebook_data)
        cells = self.notebook_data.get("cells", [])
        viz_cells = [
            self._get_cell_source(c)
            for c in cells
            if c.get("cell_type") == "code"
            and any(
                fn in self._get_cell_source(c)
                for fn in (
                    "summarize_phase3_benchmarks",
                    "summarize_telemetry",
                    "summarize_hardware_profile",
                    "summarize_vtk_snapshots",
                )
            )
        ]
        self.assertEqual(len(viz_cells), 4)

        def exec_viz_cells(repo_root, runs_root):
            outputs = []
            for idx, src in enumerate(viz_cells):
                patched = src.replace('"/content/HARMONY/runs"', repr(runs_root))
                patched = patched.replace('"/content/HARMONY"', repr(repo_root))
                patched = re.sub(r'^%cd\s+.*$', 'pass', patched, flags=re.MULTILINE)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(patched, f"<viz_cell_{idx}>", "exec"), {})
                outputs.append(buf.getvalue())
            return outputs

        # 1) Empty runs_root: must not raise when RUNS_DIR or optional artifacts are absent
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_outputs = exec_viz_cells(REPO_ROOT, os.path.join(tmpdir, "runs"))
            self.assertEqual(len(empty_outputs), 4)
            for out in empty_outputs:
                self.assertIn("ADR-0002", out)

        # 2) Populated synthetic RUNS_DIR
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_root = os.path.join(tmpdir, "runs")
            run_dir = os.path.join(runs_root, "colab_20261218_120000")
            his_dir = os.path.join(run_dir, "vtk_snapshots", "his")
            os.makedirs(his_dir, exist_ok=True)
            with open(os.path.join(run_dir, "kneighbor_erad.csv"), "w", encoding="utf-8") as f:
                f.write("iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\n0,0.02,compute,0,0.0,gpu_opencl\n")
            with open(os.path.join(run_dir, "kneighbor_hwtopolb.csv"), "w", encoding="utf-8") as f:
                f.write("iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\n0,0.01,rebalance,1,0.005,gpu_opencl\n")
            with open(os.path.join(run_dir, "hardware_telemetry.log"), "w", encoding="utf-8") as f:
                f.write("colab, 0, 2026/12/18 12:00:00, Tesla T4, 72, 95, 1300, 5000, 65.0, SwThermalSlowdown\n")
            with open(os.path.join(run_dir, "topo_probe_measured.json"), "w", encoding="utf-8") as f:
                json.dump({"synthetic": False, "pcie_latency_ns": [1200.0], "pcie_bandwidth_gbps": [14.0], "mpi_latency_ns": [0.0, 400.0, 400.0, 0.0], "mpi_bandwidth_gbps": [0.0, 9.0, 9.0, 0.0]}, f)
            with open(os.path.join(run_dir, "migration_profile.txt"), "w", encoding="utf-8") as f:
                f.write("Max_Volume_Bytes\tm_TempoPorByte\tb_Latencia\n4096\t1.5e-09\t2.0e-05\n")
            with open(os.path.join(his_dir, "his_0000.vtk"), "w", encoding="utf-8") as f:
                f.write("# vtk DataFile Version 3.0\nHIS\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 0.1 0.1 0.1\nPOINT_DATA 4\nSCALARS A_antigen float 1\nLOOKUP_TABLE default\n1.0 2.0 3.0 4.0\n")

            pop_outputs = exec_viz_cells(REPO_ROOT, runs_root)
            self.assertIn("kneighbor", pop_outputs[0])
            self.assertIn("SwThermalSlowdown", pop_outputs[1])
            self.assertIn("1200.0", pop_outputs[2])
            self.assertIn("his_0000.vtk", pop_outputs[3])

            # 3) Exercise matplotlib plotting branches with a lightweight mock pyplot
            recorded_suptitles = []
            show_calls = []

            class FakeAxis:
                def plot(self, *args, **kwargs):
                    return None

                def bar(self, *args, **kwargs):
                    return None

                def scatter(self, *args, **kwargs):
                    return None

                def imshow(self, *args, **kwargs):
                    return object()

                def text(self, *args, **kwargs):
                    return None

                def set_title(self, *args, **kwargs):
                    return None

                def set_xlabel(self, *args, **kwargs):
                    return None

                def set_ylabel(self, *args, **kwargs):
                    return None

                def set_xticks(self, *args, **kwargs):
                    return None

                def set_xticklabels(self, *args, **kwargs):
                    return None

                def set_xscale(self, *args, **kwargs):
                    return None

                def grid(self, *args, **kwargs):
                    return None

                def legend(self, *args, **kwargs):
                    return None

            class FakeFig:
                def suptitle(self, title, *args, **kwargs):
                    recorded_suptitles.append(title)

                def colorbar(self, *args, **kwargs):
                    return None

            fake_plt = types.ModuleType("matplotlib.pyplot")

            def fake_subplots(nrows=1, ncols=1, **kwargs):
                axes = [[FakeAxis() for _ in range(ncols)] for _ in range(nrows)]
                if not kwargs.get("squeeze", True):
                    return FakeFig(), axes
                if nrows == 1 and ncols == 1:
                    return FakeFig(), axes[0][0]
                if nrows == 1:
                    return FakeFig(), axes[0]
                return FakeFig(), axes

            fake_plt.subplots = fake_subplots
            fake_plt.tight_layout = lambda *a, **kw: None
            fake_plt.show = lambda *a, **kw: show_calls.append(True)

            fake_mpl = types.ModuleType("matplotlib")
            fake_mpl.pyplot = fake_plt

            with mock.patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}):
                exec_viz_cells(REPO_ROOT, runs_root)

            self.assertEqual(len(show_calls), 4)
            self.assertEqual(len(recorded_suptitles), 4)
            for title in recorded_suptitles:
                self.assertIn("ADR-0002", title)

        # 4) Non-finite VTK slice (min/max == None) must not raise TypeError when formatting
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_root = os.path.join(tmpdir, "runs")
            his_dir = os.path.join(runs_root, "colab_20261218_120000", "vtk_snapshots", "his")
            os.makedirs(his_dir, exist_ok=True)
            with open(os.path.join(his_dir, "his_0000.vtk"), "w", encoding="utf-8") as f:
                f.write("# vtk DataFile Version 3.0\nHIS\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 0.1 0.1 0.1\nPOINT_DATA 4\nSCALARS A_antigen float 1\nLOOKUP_TABLE default\nnan nan nan nan\n")
            nan_outputs = exec_viz_cells(REPO_ROOT, runs_root)
            self.assertIn("min=N/A", nan_outputs[3])
            self.assertIn("max=N/A", nan_outputs[3])


if __name__ == "__main__":
    unittest.main()
