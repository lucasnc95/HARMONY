"""Hermetic offline tests for colab/comparative_summary.py `summary` mode.

Covers summary aggregation math (median/MAD/IQR/p95/min/max/n, stats_limited
when n<5), grouping by (ref_side,workload,policy,ranks,device) and by
(...,profile_name) for projections, numeric deltas/ratios vs dynamic_threshold
and vs current ref, no winner/better/worse field, and t_delta_raw_s /
clamped_to_zero awareness for projections. All fixtures are synthetic; no GPU
or MPI is required.
"""

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))


class TestColabSummaryStats(unittest.TestCase):
    """Tests for the summary statistics helpers (median/MAD/IQR/p95/min/max/n)."""

    def test_compute_group_stats_full_set(self):
        import comparative_summary as cs

        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        stats = cs._compute_group_stats(values)
        self.assertEqual(stats["n"], 10)
        self.assertFalse(stats["stats_limited"])
        self.assertAlmostEqual(stats["median"], 5.5, places=6)
        self.assertAlmostEqual(stats["min"], 1.0, places=6)
        self.assertAlmostEqual(stats["max"], 10.0, places=6)
        # MAD: median of |x - 5.5| = [4.5,3.5,2.5,1.5,0.5,0.5,1.5,2.5,3.5,4.5] -> median 2.5
        self.assertAlmostEqual(stats["mad"], 2.5, places=6)
        self.assertIsNotNone(stats["iqr"])
        self.assertIsNotNone(stats["p95"])

    def test_compute_group_stats_limited_when_n_lt_5(self):
        import comparative_summary as cs

        stats = cs._compute_group_stats([1.0, 2.0, 3.0])
        self.assertEqual(stats["n"], 3)
        self.assertTrue(stats["stats_limited"])
        self.assertAlmostEqual(stats["median"], 2.0, places=6)

    def test_compute_group_stats_not_limited_when_n_ge_5(self):
        import comparative_summary as cs

        stats = cs._compute_group_stats([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["n"], 5)
        self.assertFalse(stats["stats_limited"])

    def test_compute_group_stats_empty(self):
        import comparative_summary as cs

        stats = cs._compute_group_stats([])
        self.assertEqual(stats["n"], 0)
        self.assertTrue(stats["stats_limited"])
        self.assertIsNone(stats["median"])
        self.assertIsNone(stats["min"])
        self.assertIsNone(stats["max"])

    def test_extract_verification_checksum_only_is_unverified(self):
        import comparative_summary as cs

        status, detail = cs.classify_verification(
            0, "", {"Checksum": "4960414f60b28783"}
        )
        self.assertEqual(status, "UNVERIFIED")
        self.assertIn("Checksum=4960414f60b28783", detail)
        self.assertIn("exit_code=0", detail)

    def test_extract_verification_checksum_in_log_only_is_unverified(self):
        import comparative_summary as cs

        status, detail = cs.classify_verification(
            0, "Completed. Checksum=f19aa7c0dbe33463", {}
        )
        self.assertEqual(status, "UNVERIFIED")
        self.assertIn("Checksum=f19aa7c0dbe33463", detail)
        self.assertIn("exit_code=0", detail)

    def test_extract_verification_explicit_pass_is_pass(self):
        import comparative_summary as cs

        status, detail = cs.classify_verification(
            0, "", {"Verification": "passed"}
        )
        self.assertEqual(status, "PASS")
        self.assertIn("Verification=passed", detail)

    def test_extract_verification_checksum_with_explicit_pass_is_pass(self):
        import comparative_summary as cs

        status, detail = cs.classify_verification(
            0, "", {"Verification": "passed (sequential CPU reference)", "Checksum": "1234abcd"}
        )
        self.assertEqual(status, "PASS")
        self.assertIn("Verification=passed", detail)
        self.assertIn("Checksum=1234abcd", detail)

    def test_extract_verification_failed_text_is_fail(self):
        import comparative_summary as cs

        status, detail = cs.classify_verification(
            0, "", {"Verification": "FAILED (tolerance exceeded)", "Checksum": "1234abcd"}
        )
        self.assertEqual(status, "FAIL")

    def test_extract_verification_exit_code_nonzero_is_fail(self):
        import comparative_summary as cs

        status, detail = cs.classify_verification(
            1, "", {"Checksum": "1234abcd"}
        )
        self.assertEqual(status, "FAIL")
        self.assertIn("exit_code=1", detail)

    def test_extract_verification_missing_exit_metadata_is_unverified(self):
        import comparative_summary as cs

        status, detail = cs.classify_verification(
            None, "", {}, missing_exit_detail="missing exit metadata"
        )
        self.assertEqual(status, "UNVERIFIED")
        self.assertEqual(detail, "missing exit metadata")


class _FixtureWriter:
    """Builds synthetic manifest + samples + projections fixtures in a temp dir."""

    def __init__(self, tmpdir: Path):
        self.tmpdir = tmpdir
        self.runs_dir = tmpdir / "runs" / "colab_compare_run"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def write_manifest(self, baseline_ref="4b53488899c8697c257f08fb3b22693da2b4c4ef"):
        manifest = {
            "schema_version": "1.0",
            "run_id": "run-fixt-0001",
            "refs": {
                "candidate": {"ref": "HEAD", "commit_sha": "aaaa1111", "policies": ["off", "dynamic_threshold", "adaptive"]},
                "baseline": {"ref": baseline_ref, "commit_sha": "bbbb2222", "policies": ["dynamic_threshold"]},
                "official_baseline_policy": "dynamic_threshold",
                "sides": ["candidate", "baseline"],
            },
            "feedback_bias_note": "Mode A feedback bias note.",
            "boundary_note": "Pre-Cluster Validation boundary note.",
            "network_profiles_ref": str(COLAB_DIR / "cluster_profiles.json"),
            "telemetry": {"artifact_path": str(self.runs_dir / "hardware_telemetry.log")},
            "session": {"verdict": "GO", "compatible_for_relative_compare": True},
        }
        path = self.runs_dir / "comparative_manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return path

    def write_samples_csv(self, rows):
        """rows: list of dicts with sample_id, variant(ref_side), workload, policy, ranks, device, wall_time_s, ..."""
        columns = [
            "sample_id", "workload", "phase", "timed", "variant", "git_ref", "policy", "algo",
            "ranks", "device", "order_mode", "repetition", "aba_slot", "seed", "run_index",
            "wall_time_s", "peak_step_time_s", "migration_count", "bytes_moved", "migration_time_s",
            "verification_status", "verification_detail", "exit_code",
        ]
        path = self.runs_dir / "comparative_samples.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({c: row.get(c, "") for c in columns})
        return path

    def write_projections_csv(self, rows):
        """rows: list of dicts keyed by sample_id with projection fields."""
        columns = [
            "sample_id", "profile_name", "variant", "latency_us", "bandwidth_GBps", "asymmetry_ratio",
            "comm_scope", "B_used", "M_used", "bytes_unknown", "messages_unknown", "modeled_parametric",
            "t_hockney_s", "t_hockney_reference_s", "t_comm_modeled_s", "t_projected_s",
            "t_projected_incremental_s", "projection_kind", "t_delta_raw_s", "clamped_to_zero",
            "wall_real_s", "comm_measured_local_s", "B_halo_fixed", "M_halo_fixed", "B_rebalance",
            "M_rebalance", "b_m_assumption", "notes", "feedback_bias_note", "value_domain",
        ]
        path = self.runs_dir / "network_projections.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({c: row.get(c, "") for c in columns})
        return path


class TestColabSummaryAggregation(unittest.TestCase):
    """Tests for build_comparative_summary grouping and delta/ratio computation."""

    def _make_samples(self):
        # candidate side: cardiac ranks=2, dynamic_threshold (ref) vs adaptive vs off(ranks=1, n=1 => limited)
        # baseline side: cardiac ranks=2, dynamic_threshold (current ref)
        rows = []
        # candidate / cardiac / dynamic_threshold / np2 : median 2.4
        for i, w in enumerate([2.0, 2.2, 2.4, 2.6, 2.8]):
            rows.append({
                "sample_id": f"c_dt_np2_r{i}", "workload": "cardiac", "phase": "timed", "timed": True,
                "variant": "candidate", "git_ref": "aaaa1111", "policy": "dynamic_threshold", "algo": "default",
                "ranks": 2, "device": "all", "order_mode": "rotated", "repetition": i, "aba_slot": "",
                "seed": 42 + i, "run_index": i, "wall_time_s": w,
                "peak_step_time_s": w / 2.0, "migration_count": 3, "bytes_moved": 4096,
                "migration_time_s": 0.05, "verification_status": "PASS", "verification_detail": "ok", "exit_code": 0,
            })
        # candidate / cardiac / adaptive / np2 : median 1.2
        for i, w in enumerate([1.0, 1.1, 1.2, 1.3, 1.4]):
            rows.append({
                "sample_id": f"c_ad_np2_r{i}", "workload": "cardiac", "phase": "timed", "timed": True,
                "variant": "candidate", "git_ref": "aaaa1111", "policy": "adaptive", "algo": "default",
                "ranks": 2, "device": "all", "order_mode": "rotated", "repetition": i, "aba_slot": "",
                "seed": 42 + i, "run_index": 100 + i, "wall_time_s": w,
                "peak_step_time_s": w / 2.0, "migration_count": 1, "bytes_moved": 1024,
                "migration_time_s": 0.02, "verification_status": "PASS", "verification_detail": "ok", "exit_code": 0,
            })
        # candidate / cardiac / off / np1 : n=1 => stats_limited
        rows.append({
            "sample_id": "c_off_np1_r0", "workload": "cardiac", "phase": "timed", "timed": True,
            "variant": "candidate", "git_ref": "aaaa1111", "policy": "off", "algo": "default",
            "ranks": 1, "device": "all", "order_mode": "rotated", "repetition": 0, "aba_slot": "",
            "seed": 42, "run_index": 200, "wall_time_s": 3.0,
            "peak_step_time_s": 1.5, "migration_count": 0, "bytes_moved": 0,
            "migration_time_s": 0.0, "verification_status": "PASS", "verification_detail": "ok", "exit_code": 0,
        })
        # baseline / cardiac / dynamic_threshold / np2 : current ref, median 2.3
        for i, w in enumerate([2.1, 2.2, 2.3, 2.4, 2.5]):
            rows.append({
                "sample_id": f"b_dt_np2_r{i}", "workload": "cardiac", "phase": "timed", "timed": True,
                "variant": "baseline", "git_ref": "bbbb2222", "policy": "dynamic_threshold", "algo": "default",
                "ranks": 2, "device": "all", "order_mode": "rotated", "repetition": i, "aba_slot": "",
                "seed": 42 + i, "run_index": 300 + i, "wall_time_s": w,
                "peak_step_time_s": w / 2.0, "migration_count": 3, "bytes_moved": 4096,
                "migration_time_s": 0.05, "verification_status": "PASS", "verification_detail": "ok", "exit_code": 0,
            })
        return rows

    def _make_projections(self, sample_by_id):
        rows = []
        # S1 = candidate/cardiac/adaptive/np2 ; S2 = candidate/cardiac/dynamic_threshold/np2
        s1 = [s for s in self._make_samples() if s["sample_id"].startswith("c_ad_np2")][0]
        s2 = [s for s in self._make_samples() if s["sample_id"].startswith("c_dt_np2")][0]
        pairs = [
            (s1["sample_id"], "loopback_reference", 1.2, 0.0, "false"),  # reference increment 0
            (s1["sample_id"], "lan_10g", 1.5, 0.3, "false"),
            (s1["sample_id"], "lan_10g", 1.6, 0.4, "false"),
            (s1["sample_id"], "eth_congested", 3.0, 1.8, "false"),
            (s1["sample_id"], "eth_congested", 3.2, 2.0, "false"),
            (s2["sample_id"], "lan_10g", 2.7, 0.3, "false"),
            (s2["sample_id"], "lan_10g", 2.8, 0.4, "false"),
        ]
        for sample_id, profile, tp, delta, clamped in pairs:
            rows.append({
                "sample_id": sample_id, "profile_name": profile, "variant": "candidate",
                "latency_us": "150.0", "bandwidth_GBps": "1.25", "asymmetry_ratio": "1.0",
                "comm_scope": "per_rank_critical_path", "B_used": "1048576", "M_used": "100",
                "bytes_unknown": "false", "messages_unknown": "false", "modeled_parametric": "false",
                "t_hockney_s": tp, "t_hockney_reference_s": "1.2", "t_comm_modeled_s": tp,
                "t_projected_s": tp, "t_projected_incremental_s": "", "projection_kind": "substitution_measured_local_comm",
                "t_delta_raw_s": delta, "clamped_to_zero": clamped,
                "wall_real_s": str(sample_by_id[sample_id]["wall_time_s"]) if sample_id in sample_by_id else "",
                "comm_measured_local_s": "", "B_halo_fixed": "524288", "M_halo_fixed": "50",
                "B_rebalance": "524288", "M_rebalance": "50",
                "b_m_assumption": "per-rank critical-path bytes/messages used as-is.",
                "notes": "", "feedback_bias_note": "Mode A feedback bias.", "value_domain": "modeled",
            })
        return rows

    def test_summary_measured_grouping_and_stats(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            fw = _FixtureWriter(tmpdir)
            fw.write_manifest()
            samples = self._make_samples()
            fw.write_samples_csv(samples)

            summary = cs.build_comparative_summary(
                runs_dir=str(fw.runs_dir),
                current_ref_side="baseline",
            )
            json_path = fw.runs_dir / "comparative_summary.json"
            csv_path = fw.runs_dir / "comparative_summary.csv"
            self.assertTrue(json_path.is_file())
            self.assertTrue(csv_path.is_file())

            groups = { (g["ref_side"], g["workload"], g["policy"], g["ranks"], g["device"], g["metric"]): g
                       for g in summary["measured_groups"] }

            # candidate / cardiac / dynamic_threshold / np2 / wall_time_s : median 2.4, n=5, not limited
            g = groups[("candidate", "cardiac", "dynamic_threshold", 2, "all", "wall_time_s")]
            self.assertEqual(g["n"], 5)
            self.assertFalse(g["stats_limited"])
            self.assertAlmostEqual(g["median"], 2.4, places=6)
            self.assertAlmostEqual(g["mad"], 0.2, places=6)
            self.assertIsNotNone(g["iqr"])
            self.assertIsNotNone(g["p95"])
            self.assertAlmostEqual(g["min"], 2.0, places=6)
            self.assertAlmostEqual(g["max"], 2.8, places=6)
            # vs dynamic_threshold (self): delta 0, ratio 1
            self.assertAlmostEqual(g["delta_vs_dynamic_threshold"], 0.0, places=6)
            self.assertAlmostEqual(g["ratio_vs_dynamic_threshold"], 1.0, places=6)
            # vs current ref (baseline dt median 2.3): delta 0.1
            self.assertAlmostEqual(g["delta_vs_current_ref"], 0.1, places=6)
            self.assertAlmostEqual(g["ratio_vs_current_ref"], 2.4 / 2.3, places=6)
            self.assertEqual(g["value_domain"], "measured_real")

            # candidate / cardiac / adaptive / np2 : median 1.2; delta vs dt = -1.2, ratio 0.5
            g = groups[("candidate", "cardiac", "adaptive", 2, "all", "wall_time_s")]
            self.assertEqual(g["n"], 5)
            self.assertAlmostEqual(g["median"], 1.2, places=6)
            self.assertAlmostEqual(g["delta_vs_dynamic_threshold"], -1.2, places=6)
            self.assertAlmostEqual(g["ratio_vs_dynamic_threshold"], 0.5, places=6)

            # candidate / cardiac / off / np1 : n=1 => stats_limited
            g = groups[("candidate", "cardiac", "off", 1, "all", "wall_time_s")]
            self.assertEqual(g["n"], 1)
            self.assertTrue(g["stats_limited"])

            # No winner/better/worse field anywhere
            payload = json.dumps(summary)
            self.assertNotIn("winner", payload.lower())
            self.assertNotIn("better", payload.lower())
            self.assertNotIn("worse", payload.lower())

    def test_summary_no_winner_field_in_csv_and_json(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            fw = _FixtureWriter(tmpdir)
            fw.write_manifest()
            fw.write_samples_csv(self._make_samples())
            cs.build_comparative_summary(runs_dir=str(fw.runs_dir), current_ref_side="baseline")
            json_text = (fw.runs_dir / "comparative_summary.json").read_text(encoding="utf-8")
            csv_text = (fw.runs_dir / "comparative_summary.csv").read_text(encoding="utf-8")
            for text in (json_text, csv_text):
                low = text.lower()
                self.assertNotIn("winner", low)
                self.assertNotIn("better", low)
                self.assertNotIn("worse", low)

    def test_summary_projections_grouping_by_profile_and_clamped_awareness(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            fw = _FixtureWriter(tmpdir)
            fw.write_manifest()
            samples = self._make_samples()
            fw.write_samples_csv(samples)
            sample_by_id = {s["sample_id"]: s for s in samples}
            fw.write_projections_csv(self._make_projections(sample_by_id))

            summary = cs.build_comparative_summary(
                runs_dir=str(fw.runs_dir), current_ref_side="baseline",
            )
            proj = { (g["ref_side"], g["workload"], g["policy"], g["ranks"], g["device"], g["profile_name"], g["metric"]): g
                     for g in summary["projection_groups"] }

            # candidate/cardiac/adaptive/np2/lan_10g : n=2 => stats_limited, median 1.55
            g = proj[("candidate", "cardiac", "adaptive", 2, "all", "lan_10g", "t_projected_s")]
            self.assertEqual(g["n"], 2)
            self.assertTrue(g["stats_limited"])
            self.assertAlmostEqual(g["median"], 1.55, places=6)

            # candidate/cardiac/adaptive/np2/eth_congested : n=2 => stats_limited
            g = proj[("candidate", "cardiac", "adaptive", 2, "all", "eth_congested", "t_projected_s")]
            self.assertEqual(g["n"], 2)
            self.assertTrue(g["stats_limited"])
            self.assertAlmostEqual(g["median"], 3.1, places=6)

            # clamped_to_zero awareness present
            self.assertIn("clamped_to_zero_count", g)
            self.assertIn("clamped_to_zero_any", g)
            self.assertIn("t_delta_raw_s_median", g)

            # reference profile loopback_reference group: delta 0, increment 0
            gref = proj[("candidate", "cardiac", "adaptive", 2, "all", "loopback_reference", "t_projected_s")]
            self.assertAlmostEqual(gref["median"], 1.2, places=6)

            # value_domain modeled
            for group in summary["projection_groups"]:
                self.assertEqual(group["value_domain"], "modeled")

            # No winner field
            payload = json.dumps(summary)
            self.assertNotIn("winner", payload.lower())
            self.assertNotIn("better", payload.lower())
            self.assertNotIn("worse", payload.lower())

    def test_summary_graceful_with_missing_artifacts(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "empty_runs"
            runs_dir.mkdir(parents=True, exist_ok=True)
            summary = cs.build_comparative_summary(runs_dir=str(runs_dir), current_ref_side="baseline")
            self.assertEqual(summary["measured_groups"], [])
            self.assertEqual(summary["projection_groups"], [])
            self.assertEqual(summary["group_count"], 0)
            self.assertIn("feedback_bias_note", summary)
            self.assertIn("boundary_note", summary)

    def test_summary_cli_subcommand_writes_artifacts(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            fw = _FixtureWriter(tmpdir)
            fw.write_manifest()
            fw.write_samples_csv(self._make_samples())
            sample_by_id = {s["sample_id"]: s for s in self._make_samples()}
            fw.write_projections_csv(self._make_projections(sample_by_id))

            rc = cs.main([
                "summary",
                "--runs-dir", str(fw.runs_dir),
                "--current-ref-side", "baseline",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((fw.runs_dir / "comparative_summary.json").is_file())
            self.assertTrue((fw.runs_dir / "comparative_summary.csv").is_file())
            summary = json.loads((fw.runs_dir / "comparative_summary.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(summary["measured_groups"]), 1)

    def test_non_baseline_policy_on_current_ref_side_computes_real_delta(self):
        import comparative_summary as cs

        samples = [
            {
                "sample_id": f"b-dt-{i}", "variant": "baseline", "workload": "cardiac",
                "policy": "dynamic_threshold", "ranks": 2, "device": "all",
                "timed": "true", "phase": "timed",
                "wall_time_s": 2.0, "peak_step_time_s": 0.2, "migration_time_s": 0.1,
                "migration_count": 1, "bytes_moved": 100,
            }
            for i in range(5)
        ] + [
            {
                "sample_id": f"b-off-{i}", "variant": "baseline", "workload": "cardiac",
                "policy": "off", "ranks": 2, "device": "all",
                "timed": "true", "phase": "timed",
                "wall_time_s": 2.5, "peak_step_time_s": 0.25, "migration_time_s": 0.0,
                "migration_count": 0, "bytes_moved": 0,
            }
            for i in range(5)
        ]
        groups = cs.build_measured_groups(
            samples,
            official_baseline_policy="dynamic_threshold",
            current_ref_side="baseline",
        )
        by_key = {(g["ref_side"], g["policy"], g["metric"]): g for g in groups}
        off_wall = by_key[("baseline", "off", "wall_time_s")]
        self.assertAlmostEqual(off_wall["delta_vs_current_ref"], 0.5, places=6)
        self.assertAlmostEqual(off_wall["ratio_vs_current_ref"], 1.25, places=6)
        dt_wall = by_key[("baseline", "dynamic_threshold", "wall_time_s")]
        self.assertAlmostEqual(dt_wall["delta_vs_current_ref"], 0.0, places=6)
        self.assertAlmostEqual(dt_wall["ratio_vs_current_ref"], 1.0, places=6)

    def test_plan_cli_smoke_mode_uses_smoke_presets(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            out = runs_dir / "comparative_manifest.json"
            rc = cs.main([
                "plan",
                "--runs-dir", str(runs_dir),
                "--output", str(out),
                "--mode", "smoke",
                "--visible-slots", "2",
            ])
            self.assertEqual(rc, 0)
            manifest = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(manifest["matrix"]["workloads"], list(cs.SMOKE_WORKLOADS))
            self.assertEqual(
                manifest["matrix"]["candidate_policies"], list(cs.SMOKE_CANDIDATE_POLICIES)
            )

    def test_aggregate_emits_frozen_24_column_samples_schema(self):
        import comparative_summary as cs

        expected_cols = [
            "sample_id", "workload", "phase", "timed", "variant", "git_ref", "policy",
            "algo", "ranks", "device", "order_mode", "repetition", "aba_slot", "seed",
            "run_index", "wall_time_s", "loop_time_s", "peak_step_time_s",
            "migration_count", "bytes_moved", "migration_time_s",
            "verification_status", "verification_detail", "exit_code",
        ]
        self.assertEqual(len(expected_cols), 24)
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "agg"
            runs_dir.mkdir()
            (runs_dir / "comparative_manifest.json").write_text(json.dumps({
                "samples": [{
                    "sample_id": "s1", "workload": "his", "phase": "timed", "timed": True,
                    "variant": "candidate", "git_ref": "HEAD", "policy": "adaptive",
                    "algo": "default", "ranks": 2, "device": "all",
                    "order_mode": "rotated", "repetition": 1, "aba_slot": "",
                    "seed": 1, "run_index": 0, "artifacts": {},
                }],
            }), encoding="utf-8")
            cs.aggregate_comparative_results(runs_dir)
            with (runs_dir / "comparative_samples.csv").open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, expected_cols)
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["phase"], "timed")
            self.assertEqual(rows[0]["timed"], "true")
            self.assertEqual(rows[0]["loop_time_s"], "NA")


if __name__ == "__main__":
    unittest.main()
