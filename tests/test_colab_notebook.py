#!/usr/bin/env python3
"""Structural and safety checks for colab/harmony_colab.ipynb (ADR-0004)."""

import ast
import json
import os
import re
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOTEBOOK_PATH = os.path.join(ROOT_DIR, "colab", "harmony_colab.ipynb")

EXPECTED_PBS_SCRIPTS = (
    "scripts/pbs/paper_n1.pbs",
    "scripts/pbs/paper_n2.pbs",
    "scripts/pbs/paper_n3.pbs",
    "scripts/pbs/paper_gpu1.pbs",
    "scripts/pbs/adaptive_n1.pbs",
    "scripts/pbs/adaptive_n2.pbs",
    "scripts/pbs/adaptive_n3.pbs",
    "scripts/pbs/stats_n1.pbs",
    "scripts/pbs/stats_n2.pbs",
    "scripts/pbs/job_harmony_super.pbs",
    "scripts/pbs/job_harmony_balance_modes.pbs",
    "scripts/pbs/job_harmony_erad_hwtopolb.pbs",
)

RETIRED_REFERENCES = (
    "colab/build.sh",
    "colab/README.md",
    "run_validation.sh",
    "run_comparative_benchmarks.sh",
    "visualize_validation.py",
    "comparative_summary.py",
    "session_audit",
    "metrics_extract",
    "network_model",
    "opencl_microbench",
    "telemetry_collector",
    "HARMONY_benchmarks",
    "session_audit_colab",
    "cluster_profiles.json",
    "METRICS_SCHEMA.md",
)


def load_notebook():
    with open(NOTEBOOK_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def cell_source(cell):
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def notebook_text(nb):
    return "\n\n".join(cell_source(cell) for cell in nb.get("cells", []))


class TestColabNotebook(unittest.TestCase):
    def setUp(self):
        self.nb = load_notebook()
        self.cells = self.nb.get("cells", [])
        self.text = notebook_text(self.nb)

    def test_valid_nbformat_4_and_cell_count(self):
        self.assertEqual(self.nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(self.cells), 12)
        self.assertLessEqual(len(self.cells), 16)
        for idx, cell in enumerate(self.cells):
            self.assertIn(cell.get("cell_type"), ("markdown", "code"), f"cell {idx}")
            self.assertIn("source", cell, f"cell {idx}")
            self.assertIn("metadata", cell, f"cell {idx}")

    def test_code_cells_have_valid_python_ast_without_magics(self):
        for idx, cell in enumerate(self.cells):
            if cell.get("cell_type") != "code":
                continue
            stripped_lines = []
            for line in cell_source(cell).splitlines():
                if line.lstrip().startswith(("!", "%")):
                    continue
                stripped_lines.append(line)
            snippet = "\n".join(stripped_lines)
            if not snippet.strip():
                continue
            try:
                ast.parse(snippet)
            except SyntaxError as exc:
                self.fail(f"Code cell {idx} failed ast.parse: {exc}")

    def test_linear_7_section_workflow_order(self):
        section_markers = [
            "Operational Boundary",
            "## 2. Clone / Pull Repository",
            "## 3. Environment Bootstrap",
            "## 4. Full Standard Build",
            "## 5. Google Drive Persistence",
            "## 6. Submit Cluster `.pbs` Job via `qsub`",
            "## 7. Inspect Results with Official Repository Tools",
        ]
        positions = []
        for marker in section_markers:
            pos = self.text.find(marker)
            self.assertGreaterEqual(pos, 0, f"Missing section marker: {marker}")
            positions.append(pos)
        self.assertEqual(
            positions,
            sorted(positions),
            f"Notebook sections are out of order: {list(zip(section_markers, positions))}",
        )

        # Confirm each operational code cell appears in order between sections.
        code_markers = [
            "https://github.com/lucasnc95/HARMONY.git",
            "bash colab/bootstrap.sh",
            "./build.sh all",
            "drive.mount",
            "scripts/pbs/paper_n1.pbs",
            "scripts/pbs/paper_stats.sh",
        ]
        code_text = "\n\n".join(
            cell_source(cell) for cell in self.cells if cell.get("cell_type") == "code"
        )
        code_positions = []
        for marker in code_markers:
            pos = code_text.find(marker)
            self.assertGreaterEqual(pos, 0, f"Missing code marker: {marker}")
            code_positions.append(pos)
        self.assertEqual(
            code_positions,
            sorted(code_positions),
            f"Notebook code cells are out of order: {list(zip(code_markers, code_positions))}",
        )

    def test_header_states_adr_0004_operational_boundary(self):
        header = cell_source(self.cells[0])
        self.assertIn("ADR-0004", header)
        self.assertIn("Pre-Cluster Validation", header)
        self.assertIn("Local PBS Runner", header)
        self.assertRegex(header, r"(?i)cannot substitute.*multi-node.*speedup")
        self.assertIn("colab/runs_l4_s1/", header)

    def test_clone_cell_defaults_to_upstream_master(self):
        self.assertIn('REPO_URL = "https://github.com/lucasnc95/HARMONY.git"', self.text)
        self.assertIn('BRANCH = "master"', self.text)
        stale_owner = "lispz" + "1610"
        self.assertNotIn(stale_owner, self.text)

    def test_drive_persistence_symlinks_results_safely(self):
        self.assertIn("from google.colab import drive", self.text)
        self.assertIn("/content/drive/MyDrive/HARMONY_results", self.text)
        self.assertIn("is_symlink()", self.text)
        self.assertIn("symlink_to", self.text)
        self.assertIn("results.bak.", self.text)

    def test_qsub_cell_covers_existing_pbs_scripts_and_paper_cases(self):
        self.assertIn('"qsub"', self.text)
        self.assertIn('"-o"', self.text)
        self.assertIn('"-v"', self.text)
        self.assertIn("scripts/pbs/paper_cases.sh", self.text)
        for rel_path in EXPECTED_PBS_SCRIPTS:
            self.assertIn(rel_path, self.text, f"Missing PBS option: {rel_path}")
            self.assertTrue(
                os.path.isfile(os.path.join(ROOT_DIR, rel_path)),
                f"Listed PBS script does not exist: {rel_path}",
            )

    def test_inspection_cell_uses_official_repository_tools(self):
        self.assertIn("scripts/pbs/paper_stats.sh", self.text)
        self.assertIn("tools/harmony_plot.py", self.text)
        self.assertIn("SUPER_JOB_REPORT.md", self.text)
        self.assertIn("*.png", self.text)

    def test_no_retired_colab_references_or_glossary_avoid_terms(self):
        for ref in RETIRED_REFERENCES:
            self.assertNotIn(ref, self.text, f"Retired reference found: {ref}")

        glossary_path = os.path.join(ROOT_DIR, "GLOSSARY.md")
        avoid_terms = set()
        with open(glossary_path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("_Avoid_:"):
                    for term in line.split(":", 1)[1].split(","):
                        cleaned = term.strip().lower()
                        if cleaned:
                            avoid_terms.add(cleaned)
        avoid_terms.update({"orchestration", "legacy log", "old run"})

        low = self.text.lower()
        offenders = [
            term for term in sorted(avoid_terms)
            if re.search(r"\b" + re.escape(term) + r"\b", low)
        ]
        self.assertEqual(offenders, [], f"Prohibited GLOSSARY terms in notebook: {offenders}")


if __name__ == "__main__":
    unittest.main()
