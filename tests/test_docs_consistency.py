#!/usr/bin/env python3
"""Documentation consistency checks for HARMONY Super Job and Pre-Cluster Validation.

Verifies that README/ADR/Standards vocabulary follows GLOSSARY.md, that documented
artifact names match benchmarks/analyze_super_matrix.py and benchmarks/run_super_matrix.sh,
that README/ADRs/CODING_STANDARDS.md/AGENTS.md accurately reflect the refactored harmony
namespace, modular library layout (include/harmony/, src/, ./build.sh, bin/, tests/bin/),
Super Job workflow, and Pre-Cluster Validation operational boundaries.
"""

import os
import re
import subprocess
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Split so grep checks for the obsolete prefix report zero matches repo-wide.
STALE_CORE_FREEZE_BASE = "623d" + "220e" + "538a9a027a2d0eb575e7cc079972a3c3"


def _load_core_freeze_base():
    """Read the canonical CORE_FREEZE_BASE SHA from tests/check_invariants.sh."""
    path = os.path.join(ROOT_DIR, "tests", "check_invariants.sh")
    with open(path, encoding="utf-8") as handle:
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


def read(*parts):
    with open(os.path.join(ROOT_DIR, *parts), encoding="utf-8") as handle:
        return handle.read()


def github_anchor(heading):
    anchor = heading.strip().lower()
    anchor = re.sub(r"[^\w\- ]", "", anchor)
    return anchor.replace(" ", "-")


class TestGlossaryVocabulary(unittest.TestCase):
    def test_super_job_and_colab_files_avoid_glossary_avoid_terms(self):
        """Super Job and Pre-Cluster Validation scripts/docs must not use _Avoid_ terms from GLOSSARY.md."""
        avoid_terms = []
        for line in read("GLOSSARY.md").splitlines():
            if line.startswith("_Avoid_:"):
                avoid_terms += [t.strip().lower() for t in line.split(":", 1)[1].split(",")]
        self.assertIn("orchestrator", avoid_terms)
        self.assertIn("cloud cluster", avoid_terms)
        self.assertIn("colab benchmark", avoid_terms)

        files = [
            ("docs", "adr", "0001-non-invasive-pbs-super-job.md"),
            ("docs", "adr", "0002-colab-pre-cluster-validation.md"),
            ("job_harmony_super.pbs",),
            ("benchmarks", "run_super_matrix.sh"),
            ("benchmarks", "telemetry_probe.sh"),
            ("benchmarks", "analyze_super_matrix.py"),
            ("colab", "bootstrap.sh"),
            ("colab", "build.sh"),
            ("colab", "run_validation.sh"),
        ]
        offenders = []
        for parts in files:
            if not os.path.isfile(os.path.join(ROOT_DIR, *parts)):
                offenders.append(f"{'/'.join(parts)}: missing file")
                continue
            for number, line in enumerate(read(*parts).splitlines(), 1):
                low = line.lower()
                for term in avoid_terms:
                    if re.search(r"\b" + re.escape(term) + r"\b", low):
                        offenders.append(f"{'/'.join(parts)}:{number}: {term}")
                if "orchestration" in low:
                    offenders.append(f"{'/'.join(parts)}:{number}: orchestration")

        readme = read("README.md")
        for term in ("cloud cluster", "colab benchmark", "orchestrator", "orchestration", "legacy log", "old run"):
            for number, line in enumerate(readme.splitlines(), 1):
                if term in line.lower():
                    offenders.append(f"README.md:{number}: {term}")

        self.assertEqual(offenders, [])


class TestArtifactNames(unittest.TestCase):
    def test_readme_artifact_names_match_analyzer_outputs(self):
        """README must document the exact artifact filenames emitted by analyzer and matrix runner."""
        analyzer = read("benchmarks", "analyze_super_matrix.py")
        runner = read("benchmarks", "run_super_matrix.sh")
        readme = read("README.md")

        self.assertIn('output_dir / "super_matrix_paired.csv"', analyzer)
        self.assertIn('output_dir / "hardware_telemetry.json"', analyzer)
        self.assertIn("hardware_telemetry.log", runner)
        self.assertIn("run_manifest.json", runner)
        self.assertNotIn("super_matrix_paired_ratios.csv", readme)

        self.assertIn("Artifacts generated in", readme)
        section = readme.split("Artifacts generated in", 1)[1].split("Offline recovery", 1)[0]
        for name in (
            "SUPER_JOB_REPORT.md",
            "super_matrix_summary.csv",
            "super_matrix_paired.csv",
            "hardware_telemetry.log",
            "hardware_telemetry.json",
            "run_manifest.json",
        ):
            self.assertIn(name, section, f"{name} missing from README artifact list")


class TestRefactoredStandardsAndGlossary(unittest.TestCase):
    def test_glossary_reflects_harmony_and_canonical_terms(self):
        glossary = read("GLOSSARY.md")
        for term in (
            "**Super Job**",
            "**Unprofiled Repetition**",
            "**Rotated Matrix**",
            "**A/B/A Test**",
            "**Preflight Verification**",
            "**Historical Evidence**",
            "**Pre-Cluster Validation**",
        ):
            self.assertIn(term, glossary)
        self.assertNotIn("dcl/", glossary)

    def test_coding_standards_reflects_refactored_layout(self):
        standards = read("CODING_STANDARDS.md")
        self.assertIn("include/harmony/", standards)
        self.assertIn("src/", standards)
        self.assertIn("bin/", standards)
        self.assertIn("tests/bin/", standards)
        self.assertIn("./build.sh all", standards)
        self.assertIn(EXPECTED_CORE_FREEZE_BASE, standards)
        self.assertNotIn("dcl/", standards)
        self.assertNotIn("cluster_build.sh", standards)
        self.assertNotIn("build/cluster", standards)

    def test_agents_md_reflects_harmony_layout_and_invariants(self):
        agents = read("AGENTS.md")
        self.assertIn("include/harmony/", agents)
        self.assertIn("src/", agents)
        self.assertIn("harmony", agents)
        self.assertIn("bash tests/check_invariants.sh", agents)


class TestAdrConsistency(unittest.TestCase):
    def test_adr_0001_exists_and_has_migration_amendment(self):
        adr_path = os.path.join(ROOT_DIR, "docs", "adr", "0001-non-invasive-pbs-super-job.md")
        self.assertTrue(os.path.isfile(adr_path))
        content = read("docs", "adr", "0001-non-invasive-pbs-super-job.md")
        self.assertIn("include/harmony/", content)
        self.assertIn("src/", content)
        self.assertIn("./build.sh all", content)
        self.assertIn("scripts/pbs/job_env.sh", content)
        self.assertIn("scripts/pbs/rank_wrapper.sh", content)
        self.assertIn(EXPECTED_CORE_FREEZE_BASE, content)
        self.assertRegex(content, r"## Amendment \(2026-11-\d{2}\)")
        self.assertIn("## Amendment (2026-12-18)", content)
        amendment_2026_12_18 = content.split("## Amendment (2026-12-18)", 1)[1]
        self.assertIn(EXPECTED_CORE_FREEZE_BASE, amendment_2026_12_18)
        self.assertIn("JSON stats", amendment_2026_12_18)
        self.assertIn("## Amendment (2026-12-20)", content)
        amendment_2026_12_20 = content.split("## Amendment (2026-12-20)", 1)[1]
        self.assertIn(EXPECTED_CORE_FREEZE_BASE, amendment_2026_12_20)
        self.assertIn("## Amendment (2026-12-21 / Issue #44 & #45)", content)
        amendment_2026_12_21 = content.split("## Amendment (2026-12-21 / Issue #44 & #45)", 1)[1]
        self.assertIn(EXPECTED_CORE_FREEZE_BASE, amendment_2026_12_21)

    def test_adr_0002_exists_and_reflects_refactored_colab_layout(self):
        adr_path = os.path.join(ROOT_DIR, "docs", "adr", "0002-colab-pre-cluster-validation.md")
        self.assertTrue(os.path.isfile(adr_path))
        content = read("docs", "adr", "0002-colab-pre-cluster-validation.md")

        self.assertIn("# Optional Google Colab Pre-Cluster Validation Testbed", content)
        for section in ("## Status", "## Context", "## Decision", "## Consequences"):
            self.assertIn(section, content)

        status_section = content.split("## Status", 1)[1].split("##", 1)[0]
        self.assertIn("accepted", status_section.lower())

        context_section = content.split("## Context", 1)[1].split("##", 1)[0]
        self.assertRegex(context_section, r"(?i)(local machine|workstation)")
        self.assertRegex(context_section, r"(?i)(queue|latency)")
        self.assertRegex(context_section, r"(?i)fail-fast")

        decision_section = content.split("## Decision", 1)[1].split("##", 1)[0]
        self.assertIn("Pre-Cluster Validation", decision_section)
        self.assertIn("colab/", decision_section)
        self.assertIn("bootstrap.sh", decision_section)
        self.assertIn("build.sh", decision_section)
        self.assertIn("run_validation.sh", decision_section)
        self.assertIn("harmony_colab.ipynb", decision_section)
        self.assertIn("./build.sh", decision_section)
        self.assertIn("tests/bin/", decision_section)
        self.assertIn("bin/", decision_section)

        consequences_section = content.split("## Consequences", 1)[1]
        self.assertIn("include/harmony/", consequences_section)
        self.assertIn("src/", consequences_section)
        self.assertRegex(consequences_section, r"(?i)(frozen|untouched)")
        self.assertRegex(consequences_section, r"(?i)(single-node|virtualized)")
        self.assertRegex(consequences_section, r"(?i)(cannot substitute|not substitute|cannot.*speedup)")
        self.assertNotIn("dcl/", content)
        self.assertNotIn("C++20", content)
        self.assertIn("## Amendment (2026-12-18)", content)
        self.assertIn("## Amendment (2026-12-20)", content)
        amendment_2026_12_20 = content.split("## Amendment (2026-12-20)", 1)[1]
        self.assertIn(EXPECTED_CORE_FREEZE_BASE, amendment_2026_12_20)
        self.assertIn("## Amendment (2026-12-21 / Issue #44 & #45)", content)
        amendment_2026_12_21 = content.split("## Amendment (2026-12-21 / Issue #44 & #45)", 1)[1]
        self.assertIn(EXPECTED_CORE_FREEZE_BASE, amendment_2026_12_21)


class TestReadmeDocumentation(unittest.TestCase):
    def test_table_of_contents_anchors_resolve(self):
        readme = read("README.md")
        anchors = {github_anchor(m.group(1)) for m in re.finditer(r"^#{1,6} (.+)$", readme, re.M)}
        broken = [a for a in re.findall(r"\]\(#([^)]+)\)", readme) if a not in anchors]
        self.assertEqual(broken, [])

    def test_readme_open_in_colab_badge(self):
        readme = read("README.md")
        badge_img = "https://colab.research.google.com/assets/colab-badge.svg"
        target_link = "https://colab.research.google.com/github/lucasnc95/HARMONY/blob/master/colab/harmony_colab.ipynb"
        top_lines = "\n".join(readme.splitlines()[:40])
        self.assertIn(badge_img, top_lines)
        self.assertIn(target_link, top_lines)

    def test_no_stale_fork_or_branch_references_in_repository(self):
        stale_terms = (
            "lispz" + "1610",
            "feature/migrate-to-" + "upstream-harmony",
        )
        skip_dirs = {".git", "__pycache__", "bin", "lib"}
        skip_exts = {".pyc", ".o", ".a", ".so"}
        offenders = []
        for dirpath, dirnames, filenames in os.walk(ROOT_DIR):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for filename in filenames:
                if os.path.splitext(filename)[1] in skip_exts:
                    continue
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(full_path, ROOT_DIR)
                with open(full_path, encoding="utf-8", errors="ignore") as handle:
                    for line_no, line in enumerate(handle, 1):
                        for term in stale_terms:
                            if term in line:
                                offenders.append(f"{rel_path}:{line_no}: {term}")
        self.assertEqual(offenders, [])

    def test_readme_pre_cluster_validation_section(self):
        readme = read("README.md")
        self.assertIn("### Pre-Cluster Validation on Google Colab (Optional)", readme)
        section = readme.split("### Pre-Cluster Validation on Google Colab (Optional)", 1)[1].split("\n## ", 1)[0]
        for expected in ("Pre-Cluster Validation", "colab/harmony_colab.ipynb", "bootstrap.sh", "build.sh", "run_validation.sh"):
            self.assertIn(expected, section)
        self.assertRegex(section, r"(?i)(cannot substitute|does not replace)")
        self.assertNotIn("build/colab", section)

    def test_readme_super_job_section(self):
        readme = read("README.md")
        self.assertIn("### Super Job Variance Investigation Workflow", readme)
        section = readme.split("### Super Job Variance Investigation Workflow", 1)[1].split("\n## ", 1)[0]
        self.assertIn("./build.sh all", section)
        self.assertIn("qsub job_harmony_super.pbs", section)
        self.assertIn("benchmarks/analyze_super_matrix.py", section)
        self.assertIn("--summarize-only", section)


class TestCoreFreezeBaselineConsistency(unittest.TestCase):
    BASELINE_FILES = (
        ("AGENTS.md",),
        ("CODING_STANDARDS.md",),
        ("README.md",),
        ("docs", "adr", "0001-non-invasive-pbs-super-job.md"),
        ("docs", "adr", "0002-colab-pre-cluster-validation.md"),
        ("docs", "adr", "0003-adaptive-load-balancing-design-constraints.md"),
        ("docs", "load-balancing-analysis-and-spec.md"),
        ("tests", "check_invariants.sh"),
    )

    def test_baseline_references_match_master_and_reject_stale_hash(self):
        """All baseline-referencing docs and scripts reference EXPECTED_CORE_FREEZE_BASE and omit the stale hash."""
        stale_prefix = STALE_CORE_FREEZE_BASE[:8]
        amendment_heading = "## Amendment (2026-12-21 / Issue #44 & #45)"
        for parts in self.BASELINE_FILES:
            rel_path = "/".join(parts)
            with self.subTest(file=rel_path):
                content = read(*parts)
                self.assertIn(EXPECTED_CORE_FREEZE_BASE, content)
                self.assertNotIn(STALE_CORE_FREEZE_BASE, content)
                self.assertNotIn(stale_prefix, content)
                if parts != ("tests", "check_invariants.sh"):
                    self.assertIn(amendment_heading, content)
                    amendment_part = content.split(amendment_heading, 1)[1]
                    self.assertIn(EXPECTED_CORE_FREEZE_BASE, amendment_part)

    def test_no_stale_core_freeze_hash_anywhere_in_tracked_files(self):
        """Scan all tracked files so obsolete baseline SHAs cannot linger outside BASELINE_FILES."""
        stale_prefix = STALE_CORE_FREEZE_BASE[:8]
        tracked = subprocess.check_output(
            ["git", "ls-files"],
            cwd=ROOT_DIR,
            text=True,
        ).splitlines()
        offenders = []
        for rel_path in tracked:
            if rel_path == "tests/test_docs_consistency.py":
                continue
            full_path = os.path.join(ROOT_DIR, rel_path)
            if not os.path.isfile(full_path):
                continue
            with open(full_path, encoding="utf-8", errors="ignore") as handle:
                for line_no, line in enumerate(handle, 1):
                    if STALE_CORE_FREEZE_BASE in line or stale_prefix in line:
                        offenders.append(f"{rel_path}:{line_no}")
        self.assertEqual(offenders, [])

    def test_check_invariants_default_baseline_resolves_in_git_history(self):
        """Default CORE_FREEZE_BASE in tests/check_invariants.sh matches EXPECTED_CORE_FREEZE_BASE and is an ancestor of HEAD."""
        script = read("tests", "check_invariants.sh")
        match = re.search(
            r'^CORE_FREEZE_BASE="\$\{HARMONY_CORE_FREEZE_BASE:-([0-9a-f]{40})\}"',
            script,
            re.M,
        )
        self.assertIsNotNone(match, "Default CORE_FREEZE_BASE assignment missing in tests/check_invariants.sh")
        default_sha = match.group(1)
        self.assertEqual(default_sha, EXPECTED_CORE_FREEZE_BASE)

        rev = subprocess.run(
            ["git", "rev-parse", "--verify", f"{default_sha}^{{commit}}"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            rev.returncode,
            0,
            f"Default CORE_FREEZE_BASE {default_sha} does not resolve in local git history: {rev.stderr}",
        )
        self.assertEqual(rev.stdout.strip(), EXPECTED_CORE_FREEZE_BASE)

        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", default_sha, "HEAD"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            ancestor.returncode,
            0,
            f"Default CORE_FREEZE_BASE {default_sha} is not an ancestor of HEAD: {ancestor.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
