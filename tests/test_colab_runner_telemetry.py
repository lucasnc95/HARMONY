"""Hermetic offline tests for Issue #40 comparative runner + telemetry manifest behavior.

Exercises colab/comparative_summary.py build_comparative_manifest (plan seam) and
colab/run_comparative_benchmarks.sh with fixtures and temp dirs: no GPU, no real
MPI, no L4 required.
"""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import comparative_summary as cs  # noqa: E402
RUNNER_SCRIPT = COLAB_DIR / "run_comparative_benchmarks.sh"


def write_fake_binary(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)


def make_bins(tmpdir) -> tuple:
    """Create fake example/benchmark binaries; return (bin_dir, examples_dir) as strings."""
    tmpdir = Path(tmpdir)
    bin_dir = tmpdir / "bin"
    ex_dir = tmpdir / "examples"
    write_fake_binary(bin_dir / "kneighbor")
    write_fake_binary(bin_dir / "leanmd")
    for wl, rel in (("his", "his/bin/his"),
                    ("ocean", "stencil2d/bin/stencil2d"),
                    ("lu", "stencil2d/bin/stencil2d"),
                    ("map", "stencil2d/bin/stencil2d"),
                    ("cardiac", "cardiac_tissue/bin/cardiac_tissue")):
        write_fake_binary(ex_dir / rel)
    return str(bin_dir), str(ex_dir)


def make_fake_launcher(tmpdir, order_log):
    """Fake MPI launcher that records invocations and writes workload artifacts."""
    tmpdir = Path(tmpdir)
    order_log = Path(order_log)
    launcher = tmpdir / "fake_mpirun.py"
    launcher.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "log = os.environ.get('FAKE_LAUNCHER_LOG', %r)\n"
        % (str(order_log),) +
        "with open(log, 'a') as fh:\n"
        "    fh.write(' '.join(args) + '\\n')\n"
        "binary = next((a for a in args if a.endswith(\n"
        "    ('cardiac_tissue','stencil2d','kneighbor','leanmd','his'))), '')\n"
        "has_exec_report = '--execution-report' in args\n"
        "has_report_csv = '--report-csv' in args\n"
        "has_output_csv = '--output-csv' in args\n"
        "rc_idx = args.index('--report-csv') if has_report_csv else -1\n"
        "sample_dir = Path(args[rc_idx + 1]).parent if has_report_csv else Path(binary).parent\n"
        "sample_dir.mkdir(parents=True, exist_ok=True)\n"
        "(sample_dir / 'meta.json').write_text(\n"
        "    json.dumps({'exit_code': 0, 'elapsed_s': 0.1}), encoding='utf-8')\n"
        "if has_exec_report:\n"
        "    er_idx = args.index('--execution-report')\n"
        "    Path(args[er_idx + 1]).parent.mkdir(parents=True, exist_ok=True)\n"
        "    Path(args[er_idx + 1]).write_text(json.dumps({\n"
        "        'application': {'results': {'Verification': 'passed'}},\n"
        "        'run': {'wall_s': 0.1, 'iterations': 10, 'balancing_applied': 0,\n"
        "              'bytes_migrated': 0, 'migration_s': 0.0}}), encoding='utf-8')\n"
        "if has_report_csv:\n"
        "    Path(args[rc_idx + 1]).parent.mkdir(parents=True, exist_ok=True)\n"
        "    Path(args[rc_idx + 1]).write_text(\n"
        "        '#run,wall_s,iterations,mpi_processes,devices,warmup_probes,'\n"
        "        'warmup_probes_applied,balance_attempts,balance_attempts_applied,'\n"
        "        'bytes_moved\\nrun,0.1,10,1,1,0,0,0,0,0\\n', encoding='utf-8')\n"
        "if has_output_csv:\n"
        "    oc_idx = args.index('--output-csv')\n"
        "    Path(args[oc_idx + 1]).parent.mkdir(parents=True, exist_ok=True)\n"
        "    Path(args[oc_idx + 1]).write_text(\n"
        "        'iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\\n'\n"
        "        '0,0.01,compute,0,0.0,gpu_opencl\\n', encoding='utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return str(launcher)


def make_fake_nvidia_smi(tmpdir):
    """Fake nvidia-smi supporting probe (no -f) and collector (-l 1 -f)."""
    tmpdir = Path(tmpdir)
    smi = tmpdir / "bin" / "nvidia-smi"
    smi.parent.mkdir(parents=True)
    smi.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "query = next((a.split('=', 1)[1] for a in args if a.startswith('--query-gpu=')), '')\n"
        "fields = [f.strip() for f in query.split(',')]\n"
        "extra = [f for f in fields if f not in ('timestamp', 'index', 'name')]\n"
        "header = 'timestamp,index,name,' + ','.join(extra)\n"
        "data = '2026-12-21T00:00:00Z,0,GPU,' + ','.join('0.5' for _ in extra)\n"
        "if '-l' in args and '-f' in args:\n"
        "    out = Path(args[args.index('-f') + 1])\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    out.write_text(header + '\\n' + data + '\\n', encoding='utf-8')\n"
        "    time.sleep(10)\n"
        "else:\n"
        "    print(header)\n"
        "    print(data)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    smi.chmod(0o755)
    return str(smi)


class TestManifestFields(unittest.TestCase):
    """The manifest must carry all Issue #40 required fields."""

    def test_manifest_carries_required_issue40_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                workloads=["cardiac", "kneighbor"],
                policies=["dynamic_threshold", "adaptive"],
                ranks=[1, 2],
                device="all",
                algos=["erad"],
                order="rotated",
                repetitions=2,
                scale="small",
                base_seed=42,
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                baseline_ref="HEAD",
                candidate_ref="HEAD",
                mode="full",
                telemetry_enabled=True,
                telemetry_source="nvidia-smi",
                telemetry_interval_s=1,
                telemetry_artifact_path=str(Path(tmp) / "runs" / "hardware_telemetry.log"),
                network_profiles_ref=str(COLAB_DIR / "cluster_profiles.json"),
                visible_slots=4,
            )
        for key in ("run_id", "mode", "environment_boundary", "boundary_note", "runs_dir",
                    "session", "refs", "matrix", "node_model", "config", "telemetry",
                    "network_profiles_ref", "feedback_bias_note", "missing_metrics",
                    "gate_overrides", "summary_artifacts", "samples"):
            self.assertIn(key, manifest, f"missing manifest field: {key}")
        self.assertEqual(manifest["mode"], "full")
        self.assertTrue(manifest["run_id"].startswith("run-"))
        self.assertIn("cannot substitute", manifest["boundary_note"].lower())
        self.assertIn("real loopback/L4 contention", manifest["feedback_bias_note"])
        self.assertEqual(manifest["network_profiles_ref"], str(COLAB_DIR / "cluster_profiles.json"))
        self.assertEqual(manifest["gate_overrides"]["allow_warn"], False)
        self.assertEqual(manifest["gate_overrides"]["allow_cross_session"], False)

    def test_session_and_ref_traceability_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            base_bin_dir, base_ex_dir = make_bins(Path(tmp) / "basebins")
            head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                                               text=True).strip()
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                workloads=["cardiac"],
                policies=["dynamic_threshold", "adaptive"],
                ranks=[2],
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                baseline_ref="HEAD",
                candidate_ref="HEAD",
                baseline_bin_dir=base_bin_dir,
                baseline_examples_dir=base_ex_dir,
                visible_slots=4,
            )
        refs = manifest["refs"]
        self.assertIn("candidate", refs)
        self.assertIn("baseline", refs)
        self.assertEqual(refs["official_baseline_policy"], "dynamic_threshold")
        for side in ("candidate", "baseline"):
            for k in ("ref", "commit_sha", "worktree_path", "binary_hash", "policies"):
                self.assertIn(k, refs[side], f"missing {k} on {side}")
            self.assertEqual(refs[side]["commit_sha"], head_sha)
            for wl, h in refs[side]["binary_hash"].items():
                self.assertIsNotNone(h, f"missing hash for {wl} on {side}")
                self.assertEqual(len(h), 64)

    def test_default_baseline_is_dynamic_threshold_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                workloads=["cardiac"],
                policies=["dynamic_threshold", "adaptive", "off"],
                ranks=[2],
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                baseline_ref="HEAD",
                candidate_ref="HEAD",
            )
        refs = manifest["refs"]
        self.assertEqual(refs["candidate"]["policies"], ["dynamic_threshold", "adaptive", "off"])
        self.assertEqual(refs["baseline"]["policies"], ["dynamic_threshold"])
        timed = [s for s in manifest["samples"] if s["timed"]]
        baseline_pols = {s["policy"] for s in timed if s["variant"] == "baseline"}
        candidate_pols = {s["policy"] for s in timed if s["variant"] == "candidate"}
        self.assertEqual(baseline_pols, {"dynamic_threshold"})
        self.assertEqual(candidate_pols, {"dynamic_threshold", "adaptive", "off"})

    def test_full_matrix_both_refs_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                workloads=["cardiac"],
                policies=list(cs.ALL_POLICIES),
                ranks=[2],
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                baseline_ref="HEAD",
                candidate_ref="HEAD",
                full_matrix_both_refs=True,
            )
        refs = manifest["refs"]
        self.assertEqual(set(refs["baseline"]["policies"]), set(cs.ALL_POLICIES))


class TestModeSmokeAndFull(unittest.TestCase):
    """--mode smoke/full selection and presets."""

    def test_smoke_preset_is_small_and_stats_limited(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                mode="smoke",
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                visible_slots=2,
            )
        self.assertEqual(manifest["mode"], "smoke")
        self.assertEqual(manifest["matrix"]["repetitions"], 2)
        self.assertEqual(manifest["matrix"]["scale"], "small")
        self.assertEqual(set(manifest["matrix"]["workloads"]), {"kneighbor", "ocean"})
        self.assertEqual(set(manifest["refs"]["candidate"]["policies"]),
                         {"off", "dynamic_threshold", "adaptive"})
        self.assertEqual(manifest["refs"]["baseline"]["policies"], ["dynamic_threshold"])

    def test_smoke_ranks_respect_availability(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                mode="smoke",
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                visible_slots=1,
            )
        self.assertEqual(manifest["matrix"]["ranks"], [1, 2])
        self.assertTrue(manifest["matrix"]["oversubscribed_by_rank"][2])
        manifest2 = cs.build_comparative_manifest(
            runs_dir=str(Path(tmp) / "runs2"),
            mode="smoke",
            bin_dir=bin_dir,
            examples_dir=ex_dir,
            visible_slots=2,
        )
        self.assertEqual(manifest2["matrix"]["ranks"], [1, 2])

    def test_full_mode_defaults_to_five_repetitions_and_all_workloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                mode="full",
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                visible_slots=8,
            )
        self.assertEqual(manifest["mode"], "full")
        self.assertEqual(manifest["matrix"]["repetitions"], 5)
        self.assertEqual(set(manifest["matrix"]["workloads"]), set(cs.ALL_WORKLOADS))
        self.assertEqual(manifest["matrix"]["ranks"], [1, 2, 4])


class TestDynamicRanksAndOversubscribed(unittest.TestCase):
    """Ranks are detected dynamically and oversubscribed is marked per run."""

    def test_default_ranks_include_one_two_four_when_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                visible_slots=8,
            )
        self.assertEqual(manifest["matrix"]["ranks"], [1, 2, 4])
        self.assertFalse(manifest["matrix"]["oversubscribed_by_rank"][4])

    def test_oversubscribed_marked_per_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            manifest = cs.build_comparative_manifest(
                runs_dir=str(Path(tmp) / "runs"),
                ranks=[1, 2, 4, 8],
                bin_dir=bin_dir,
                examples_dir=ex_dir,
                visible_slots=4,
            )
        obs = manifest["matrix"]["oversubscribed_by_rank"]
        self.assertFalse(obs[1])
        self.assertFalse(obs[2])
        self.assertFalse(obs[4])
        self.assertTrue(obs[8])
        for s in manifest["samples"]:
            self.assertIn("oversubscribed", s)
            self.assertIn("visible_slots", s)
            self.assertEqual(s["visible_slots"], 4)
            self.assertEqual(s["oversubscribed"], cs.rank_oversubscribed(s["ranks"], 4))


class TestPlanCLI(unittest.TestCase):
    """The comparative_summary plan CLI exposes Issue #40 options."""

    def test_plan_cli_help_exposes_new_flags(self):
        res = subprocess.run(
            [sys.executable, str(COLAB_DIR / "comparative_summary.py"), "plan", "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        for flag in ("--mode", "--resume", "--allow-cross-session", "--allow-warn",
                     "--session-profile", "--session-verdict", "--current-ref",
                     "--full-matrix-both-refs", "--network-profiles",
                     "--telemetry-source", "--telemetry-interval", "--visible-slots"):
            self.assertIn(flag, res.stdout)

    def test_plan_dry_run_writes_manifest_with_mode_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = subprocess.run(
                [sys.executable, str(COLAB_DIR / "comparative_summary.py"), "plan",
                 "--runs-dir", str(runs_dir),
                 "--mode", "smoke",
                 "--workloads", "kneighbor,ocean",
                 "--ranks", "1,2",
                 "--repetitions", "2",
                 "--baseline-ref", "HEAD",
                 "--candidate-ref", "HEAD",
                 "--visible-slots", "2",
                 "--allow-warn",
                 "--session-verdict", "GO"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest_path = runs_dir / "comparative_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["mode"], "smoke")
            self.assertEqual(manifest["matrix"]["repetitions"], 2)
            self.assertTrue(manifest["gate_overrides"]["allow_warn"])
            self.assertEqual(manifest["session"]["verdict"], "GO")
            self.assertIn("boundary_note", manifest)


class TestShellRunnerIssue40(unittest.TestCase):
    """Shell-script level Issue #40 behavior (dry-run / resume / telemetry)."""

    def _run_shell(self, tmpdir, extra_args, env=None):
        return subprocess.run(
            ["bash", str(RUNNER_SCRIPT)] + extra_args,
            capture_output=True, text=True, check=False, env=env,
        )

    def _session_profile(self, path, gpu_name, verdict="GO"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        profile = {
            "schema_version": "1.0",
            "generated_at": "2026-12-21T00:00:00Z",
            "inventory": {
                "gpu": {"count": 1, "devices": [{"name": gpu_name}], "driver_version": "550.x"},
                "opencl": {"available": True, "platforms": [{"name": "NVIDIA", "version": "1.2"}]},
                "mpi": {"available": True, "version": "4.1"},
            },
            "microbenchmarks": {"meta": {"warmup": 0, "repetitions": 0}},
            "heuristics": {},
            "verdict": {
                "raw_verdict": verdict,
                "effective_verdict": verdict,
                "reasons": [],
                "override": {"allow_warn": False, "strict": False, "applied": False, "action": "none"},
            },
        }
        path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    def test_dry_run_smoke_selects_tiny_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--visible-slots", "2",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["mode"], "smoke")
            self.assertEqual(set(manifest["matrix"]["workloads"]), {"kneighbor", "ocean"})
            self.assertEqual(manifest["matrix"]["repetitions"], 2)
            self.assertEqual(manifest["matrix"]["ranks"], [1, 2])
            self.assertEqual(manifest["refs"]["baseline"]["policies"], ["dynamic_threshold"])

    def test_dry_run_full_mode_defaults_five_reps_and_all_workloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "full",
                "--runs-dir", str(runs_dir),
                "--visible-slots", "8",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["mode"], "full")
            self.assertEqual(manifest["matrix"]["repetitions"], 5)
            self.assertEqual(set(manifest["matrix"]["workloads"]), set(cs.ALL_WORKLOADS))
            self.assertEqual(manifest["matrix"]["ranks"], [1, 2, 4])

    def test_dry_run_manifest_carries_issue40_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--mode", "full",
                "--runs-dir", str(runs_dir),
                "--visible-slots", "4",
                "--allow-warn", "--allow-cross-session",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            for key in ("run_id", "session", "refs", "matrix", "node_model", "telemetry",
                        "network_profiles_ref", "feedback_bias_note", "boundary_note",
                        "missing_metrics", "gate_overrides"):
                self.assertIn(key, manifest, f"missing {key}")
            self.assertTrue(manifest["gate_overrides"]["allow_warn"])
            self.assertTrue(manifest["gate_overrides"]["allow_cross_session"])
            self.assertEqual(manifest["node_model"]["gpu_mode"], "shared_L4_contention")
            self.assertEqual(manifest["node_model"]["virtual_node"], "1 MPI rank")
            self.assertIn("real loopback/L4 contention", manifest["feedback_bias_note"])
            self.assertIn("cannot substitute", manifest["boundary_note"].lower())
            tel = manifest["telemetry"]
            self.assertTrue(tel["enabled"])
            self.assertEqual(tel["source"], "nvidia-smi")
            self.assertEqual(tel["interval_s"], 1)
            self.assertEqual(tel["artifact_path"], str(runs_dir / "hardware_telemetry.log"))
            self.assertEqual(tel["throttle_fields_probed"],
                             ["clocks_event_reasons.active", "clocks_throttle_reasons.active"])

    def test_dry_run_baseline_limited_to_dynamic_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "full",
                "--runs-dir", str(runs_dir),
                "--baseline-ref", "HEAD", "--candidate-ref", "HEAD",
                "--visible-slots", "4",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["refs"]["official_baseline_policy"], "dynamic_threshold")
            self.assertEqual(manifest["refs"]["baseline"]["policies"], ["dynamic_threshold"])
            self.assertIn("adaptive", manifest["refs"]["candidate"]["policies"])

    def test_dry_run_full_matrix_both_refs_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "full",
                "--runs-dir", str(runs_dir),
                "--baseline-ref", "HEAD", "--candidate-ref", "HEAD",
                "--full-matrix-both-refs", "--visible-slots", "4",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            all_pols = set(cs.ALL_POLICIES)
            self.assertEqual(set(manifest["refs"]["baseline"]["policies"]), all_pols)
            self.assertEqual(set(manifest["refs"]["candidate"]["policies"]), all_pols)
            self.assertEqual(manifest["matrix"]["full_matrix_both_refs"], True)

    def test_resume_blocks_incompatible_session_without_allow(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            runs_dir.mkdir()
            self._session_profile(runs_dir / "session_profile.json", "Tesla T4")
            self._session_profile(Path(tmp) / "current.json", "L4")
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--session-profile", str(Path(tmp) / "current.json"),
                "--resume",
            ])
            self.assertNotEqual(res.returncode, 0, "incompatible resume must block")
            self.assertIn("blocked", (res.stdout + res.stderr))

    def test_resume_allows_with_allow_cross_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            runs_dir.mkdir()
            self._session_profile(runs_dir / "session_profile.json", "Tesla T4")
            self._session_profile(Path(tmp) / "current.json", "L4")
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--session-profile", str(Path(tmp) / "current.json"),
                "--resume", "--allow-cross-session",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["gate_overrides"]["allow_cross_session"])
            self.assertEqual(manifest["session"]["compatible_for_relative_compare"], False)
            self.assertEqual(manifest["session"]["verdict"], "GO")

    def test_session_verdict_forwarded_from_profile_into_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            runs_dir.mkdir()
            self._session_profile(runs_dir / "session_profile.json", "Tesla T4", verdict="GO")
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--visible-slots", "2",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["session"]["verdict"], "GO")
            self.assertEqual(manifest["session"]["profile_path"], str(runs_dir / "session_profile.json"))

    def test_session_verdict_forwarded_from_cli_into_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--session-verdict", "WARN",
                "--allow-warn",
                "--visible-slots", "2",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["session"]["verdict"], "WARN")

    def test_session_verdict_remains_null_when_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--visible-slots", "2",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertIsNone(manifest["session"]["verdict"])
            self.assertIsNone(manifest["session"]["profile_path"])


class TestShellRunnerExecution(unittest.TestCase):
    """Execution-level tests using a fake MPI launcher (no GPU/MPI required)."""

    def _run_shell(self, tmpdir, extra_args, env=None):
        return subprocess.run(
            ["bash", str(RUNNER_SCRIPT)] + extra_args,
            capture_output=True, text=True, check=False, env=env,
        )

    def test_mock_execution_resume_skips_completed_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            runs_dir = Path(tmp) / "runs"
            order_log = Path(tmp) / "order.log"
            launcher = make_fake_launcher(tmp, order_log)
            env = dict(os.environ, FAKE_LAUNCHER_LOG=str(order_log))

            def run(extra):
                return self._run_shell(tmp, [
                    "--no-telemetry", "--mode", "full",
                    "--runs-dir", str(runs_dir),
                    "--bin-dir", bin_dir, "--examples-dir", ex_dir,
                    "--workloads", "cardiac,kneighbor",
                    "--policies", "dynamic_threshold,adaptive",
                    "--ranks", "2",
                    "--order", "rotated", "--repetitions", "1",
                    "--scale", "small", "--launcher", launcher,
                ] + extra, env=env)

            # First run: executes all samples.
            res = run([])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            first_calls = order_log.read_text(encoding="utf-8").splitlines() if order_log.exists() else []
            self.assertGreater(len(first_calls), 0, "first run should invoke the launcher")
            self.assertTrue((runs_dir / "comparative_summary.csv").is_file())
            self.assertTrue((runs_dir / "comparative_samples.csv").is_file())

            # Second run with --resume: all units complete, launcher not invoked again.
            res = run(["--resume"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            second_calls = order_log.read_text(encoding="utf-8").splitlines() if order_log.exists() else []
            self.assertEqual(len(second_calls), len(first_calls), "resume must skip all completed units")
            self.assertIn("SKIP", res.stdout, "resume run should log skipped samples")


class TestShellRunnerTelemetry(unittest.TestCase):
    """Telemetry artifact creation during an execution with a fake nvidia-smi."""

    def _run_shell(self, tmpdir, extra_args, env=None):
        return subprocess.run(
            ["bash", str(RUNNER_SCRIPT)] + extra_args,
            capture_output=True, text=True, check=False, env=env,
        )

    def test_execution_creates_telemetry_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            smi = make_fake_nvidia_smi(tmp)
            bin_dir, ex_dir = make_bins(tmp)
            runs_dir = Path(tmp) / "runs"
            env = dict(os.environ, PATH=str(Path(smi).parent) + os.pathsep + os.environ.get("PATH", ""))
            res = self._run_shell(tmp, [
                "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--bin-dir", bin_dir, "--examples-dir", ex_dir,
                "--workloads", "kneighbor",
                "--policies", "dynamic_threshold",
                "--ranks", "1",
                "--repetitions", "1",
                "--launcher", "true",
                "--telemetry-interval", "1",
            ], env=env)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            tel_log = runs_dir / "hardware_telemetry.log"
            self.assertTrue(tel_log.exists(), "telemetry artifact should be created")


class TestShellRunnerReviewRegressions(unittest.TestCase):
    def _run_shell(self, cwd, extra_args, env=None):
        return subprocess.run(
            ["bash", str(RUNNER_SCRIPT)] + extra_args,
            cwd=str(cwd),
            capture_output=True, text=True, check=False, env=env,
        )

    def test_gate_blocks_nogo_and_unoverridden_warn_even_outside_repo_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            # NO-GO blocks even with --allow-warn.
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--session-verdict", "NO-GO",
                "--allow-warn",
            ])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("NO-GO", res.stderr)

            # WARN blocks without --allow-warn.
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--session-verdict", "WARN",
            ])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("WARN", res.stderr)

            # WARN proceeds when --allow-warn is passed (also verifies script works outside repo root).
            res = self._run_shell(tmp, [
                "--dry-run", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--session-verdict", "WARN",
                "--allow-warn",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["session"]["verdict"], "WARN")

    def test_resume_reruns_unit_with_nonzero_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir, ex_dir = make_bins(tmp)
            runs_dir = Path(tmp) / "runs"
            order_log = Path(tmp) / "order.log"
            launcher = make_fake_launcher(tmp, order_log)
            env = dict(os.environ, FAKE_LAUNCHER_LOG=str(order_log))

            res = self._run_shell(tmp, [
                "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--bin-dir", bin_dir, "--examples-dir", ex_dir,
                "--workloads", "kneighbor",
                "--policies", "dynamic_threshold",
                "--ranks", "1",
                "--repetitions", "1",
                "--launcher", launcher,
            ], env=env)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

            # Mark the timed sample metadata as failed (exit_code=1).
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            meta_files = [
                Path(s["artifacts"]["meta_json"])
                for s in manifest["samples"]
                if s.get("timed")
            ]
            self.assertGreater(len(meta_files), 0)
            for mf in meta_files:
                data = json.loads(mf.read_text(encoding="utf-8"))
                data["exit_code"] = 1
                mf.write_text(json.dumps(data), encoding="utf-8")

            before_calls = len(order_log.read_text(encoding="utf-8").splitlines())
            res = self._run_shell(tmp, [
                "--resume", "--no-telemetry", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--bin-dir", bin_dir, "--examples-dir", ex_dir,
                "--workloads", "kneighbor",
                "--policies", "dynamic_threshold",
                "--ranks", "1",
                "--repetitions", "1",
                "--launcher", launcher,
            ], env=env)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            after_calls = len(order_log.read_text(encoding="utf-8").splitlines())
            self.assertGreater(after_calls, before_calls, "resume must rerun failed units")

    def test_pynvml_telemetry_source_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            res = self._run_shell(tmp, [
                "--dry-run", "--mode", "smoke",
                "--runs-dir", str(runs_dir),
                "--telemetry-source", "pynvml",
            ])
            self.assertNotEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("pynvml", res.stderr)
            self.assertIn("Unsupported --telemetry-source", res.stderr)

    def test_runner_does_not_use_eval_for_telemetry(self):
        script_text = RUNNER_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn('eval "${TEL_CMD_LINE}"', script_text)
        self.assertNotIn("\nTELEMETRY=1\n", script_text)


if __name__ == "__main__":
    unittest.main()
