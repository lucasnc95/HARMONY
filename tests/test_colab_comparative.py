"""Offline unit and dry-run tests for Ticket #32 comparative Colab runner and summary helpers."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "colab"
RUNNER_SCRIPT = COLAB_DIR / "run_comparative_benchmarks.sh"
NOTEBOOK_PATH = COLAB_DIR / "harmony_colab.ipynb"

if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))


class TestComparativeScheduleGeneration(unittest.TestCase):
    """Tests for schedule generation seam in colab/comparative_summary.py."""

    def test_default_rotated_schedule_covers_all_workloads_policies_and_ranks(self):
        import comparative_summary as cs

        manifest = cs.build_comparative_manifest(
            runs_dir="/tmp/fake_runs",
            workloads=list(cs.ALL_WORKLOADS),
            policies=list(cs.ALL_POLICIES),
            ranks=[1, 2],
            device="all",
            algos=["erad"],
            order="rotated",
            repetitions=3,
            scale="small",
            base_seed=42,
        )

        self.assertEqual(
            set(cs.ALL_WORKLOADS),
            {"his", "ocean", "lu", "map", "cardiac", "kneighbor", "leanmd"},
        )
        self.assertEqual(
            set(cs.ALL_POLICIES),
            {
                "off",
                "static_threshold",
                "static_profiled",
                "dynamic_threshold",
                "dynamic_profiled",
                "adaptive",
            },
        )
        self.assertIn("ADR-0002", manifest["environment_boundary"])
        self.assertIn("cannot substitute", manifest["environment_boundary"].lower())

        samples = manifest["samples"]
        warmups = [s for s in samples if s["phase"] == "warmup"]
        timed = [s for s in samples if s["phase"] == "timed"]

        # 7 workloads * 2 ranks = 14 untimed warm-ups (one per workload/rank pair)
        self.assertEqual(len(warmups), 14)
        self.assertTrue(all(not s["timed"] for s in warmups))

        # 7 workloads * 2 ranks * 6 policies * 3 repetitions = 252 timed samples
        self.assertEqual(len(timed), 252)
        self.assertTrue(all(s["timed"] for s in timed))

        # Each workload/rank group must execute its warm-up before any timed sample.
        for workload in cs.ALL_WORKLOADS:
            for np_val in (1, 2):
                group_w = [s for s in warmups if s["workload"] == workload and s["ranks"] == np_val]
                group_t = [s for s in timed if s["workload"] == workload and s["ranks"] == np_val]
                self.assertEqual(len(group_w), 1)
                self.assertLess(group_w[0]["run_index"], min(s["run_index"] for s in group_t))

        # Verify Rotated Matrix shifts policy execution order and permutes seeds across repetitions.
        cardiac_np2 = [
            s for s in timed if s["workload"] == "cardiac" and s["ranks"] == 2
        ]
        rep_orders = {
            r: [s["policy"] for s in sorted(cardiac_np2, key=lambda x: x["run_index"]) if s["repetition"] == r]
            for r in range(3)
        }
        self.assertEqual(rep_orders[0], list(cs.ALL_POLICIES))
        self.assertEqual(rep_orders[1], list(cs.ALL_POLICIES[1:]) + [cs.ALL_POLICIES[0]])
        self.assertEqual(rep_orders[2], list(cs.ALL_POLICIES[2:]) + list(cs.ALL_POLICIES[:2]))

        rep_seeds = {
            r: {s["seed"] for s in cardiac_np2 if s["repetition"] == r}
            for r in range(3)
        }
        self.assertEqual(rep_seeds[0], {42})
        self.assertEqual(rep_seeds[1], {43})
        self.assertEqual(rep_seeds[2], {44})

    def test_aba_schedule_and_cli_flags_for_workloads(self):
        import comparative_summary as cs

        manifest = cs.build_comparative_manifest(
            runs_dir="/tmp/fake_runs",
            workloads=["his", "ocean", "cardiac", "kneighbor"],
            policies=["dynamic_threshold", "adaptive"],
            ranks=[2],
            device="all",
            algos=["erad"],
            order="aba",
            repetitions=2,
            scale="small",
            base_seed=100,
        )
        timed = [s for s in manifest["samples"] if s["phase"] == "timed"]
        cardiac_r0 = [
            s for s in timed
            if s["workload"] == "cardiac" and s["repetition"] == 0
        ]
        cardiac_r0.sort(key=lambda x: x["run_index"])
        # A/B/A Test: baseline -> adaptive -> baseline under identical seed.
        self.assertEqual(
            [s["policy"] for s in cardiac_r0],
            ["dynamic_threshold", "adaptive", "dynamic_threshold"],
        )
        self.assertEqual({s["seed"] for s in cardiac_r0}, {100})
        self.assertEqual([s["aba_slot"] for s in cardiac_r0], ["A1", "B", "A2"])

        # Examples must NOT receive --seed; benchmarks MUST receive --seed.
        full_manifest = cs.build_comparative_manifest(
            runs_dir="/tmp/fake_runs",
            workloads=["his", "ocean", "cardiac", "kneighbor"],
            policies=list(cs.ALL_POLICIES),
            ranks=[2],
            device="all",
            algos=["erad"],
            order="rotated",
            repetitions=1,
            scale="small",
            base_seed=100,
        )
        full_timed = [s for s in full_manifest["samples"] if s["phase"] == "timed"]
        his_sample = next(s for s in full_timed if s["workload"] == "his" and s["policy"] == "adaptive")
        self.assertIn("--balance-mode", his_sample["command"])
        self.assertIn("adaptive", his_sample["command"])
        self.assertIn("--execution-report", his_sample["command"])
        self.assertIn("--stats-interval", his_sample["command"])
        self.assertNotIn("--seed", his_sample["command"])

        ocean_sample = next(s for s in full_timed if s["workload"] == "ocean" and s["policy"] == "dynamic_profiled")
        self.assertIn("--kernel", ocean_sample["command"])
        self.assertIn("ocean", ocean_sample["command"])
        self.assertIn("--balance-mode", ocean_sample["command"])
        self.assertIn("dynamic", ocean_sample["command"])
        self.assertIn("--balance-strategy", ocean_sample["command"])
        self.assertIn("profiled", ocean_sample["command"])

        cardiac_sample = next(s for s in full_timed if s["workload"] == "cardiac" and s["policy"] == "off")
        self.assertIn("--check", cardiac_sample["command"])
        self.assertIn("--device", cardiac_sample["command"])
        self.assertIn("all", cardiac_sample["command"])

        kn_sample = next(s for s in full_timed if s["workload"] == "kneighbor" and s["policy"] == "adaptive")
        self.assertIn("--balance-mode", kn_sample["command"])
        self.assertIn("adaptive", kn_sample["command"])
        self.assertIn("--seed", kn_sample["command"])
        self.assertIn("--output-csv", kn_sample["command"])
        self.assertIn("--report-csv", kn_sample["command"])

    def test_baseline_ref_creates_dual_variant_arms(self):
        import comparative_summary as cs

        manifest = cs.build_comparative_manifest(
            runs_dir="/tmp/fake_runs",
            workloads=["cardiac"],
            policies=["dynamic_threshold", "adaptive"],
            ranks=[2],
            device="all",
            algos=["erad"],
            order="rotated",
            repetitions=2,
            scale="small",
            base_seed=7,
            baseline_ref="4b534888",
            baseline_bin_dir="/tmp/wt/bin",
            baseline_examples_dir="/tmp/wt/examples",
        )
        timed = [s for s in manifest["samples"] if s["phase"] == "timed"]
        variants = {(s["variant"], s["policy"]) for s in timed}
        self.assertIn(("baseline", "dynamic_threshold"), variants)
        self.assertIn(("candidate", "adaptive"), variants)
        self.assertNotIn(("baseline", "adaptive"), variants)

        baseline_sample = next(s for s in timed if s["variant"] == "baseline")
        self.assertEqual(baseline_sample["git_ref"], "4b534888")
        self.assertTrue(baseline_sample["binary"].startswith("/tmp/wt/examples/"))

        candidate_sample = next(s for s in timed if s["variant"] == "candidate")
        self.assertNotEqual(candidate_sample["binary"], baseline_sample["binary"])

    def test_aba_disambiguated_sample_ids_multiple_baselines(self):
        import comparative_summary as cs

        # 1. Multi-baseline ABA schedule: dynamic_threshold and dynamic_profiled vs adaptive.
        manifest = cs.build_comparative_manifest(
            runs_dir="/tmp/fake_runs",
            workloads=["cardiac"],
            policies=["dynamic_threshold", "dynamic_profiled", "adaptive"],
            ranks=[2],
            device="all",
            algos=["erad"],
            order="aba",
            repetitions=2,
            scale="small",
            base_seed=42,
        )
        samples = manifest["samples"]
        timed = [s for s in samples if s["phase"] == "timed"]
        sample_ids = [s["sample_id"] for s in samples]

        # All sample IDs across manifest (including warmup and timed) must be unique.
        self.assertEqual(len(sample_ids), len(set(sample_ids)))

        # In repetition 0, there are two pairs:
        # Pair 1: dynamic_threshold (A1) -> adaptive (B) -> dynamic_threshold (A2)
        # Pair 2: dynamic_profiled (A1) -> adaptive (B) -> dynamic_profiled (A2)
        r0_samples = [s for s in timed if s["repetition"] == 0]
        self.assertEqual(len(r0_samples), 6)

        # Disambiguated B slots across different baseline arms
        b_samples = [s for s in r0_samples if s["aba_slot"] == "B"]
        self.assertEqual(len(b_samples), 2)
        b_sample_ids = {s["sample_id"] for s in b_samples}
        self.assertEqual(len(b_sample_ids), 2)

        dt_b = next(s for s in b_samples if "_dynamic_threshold_B" in s["sample_id"])
        dp_b = next(s for s in b_samples if "_dynamic_profiled_B" in s["sample_id"])
        self.assertEqual(dt_b["policy"], "adaptive")
        self.assertEqual(dp_b["policy"], "adaptive")
        self.assertTrue(dt_b["sample_id"].endswith("_dynamic_threshold_B"))
        self.assertTrue(dp_b["sample_id"].endswith("_dynamic_profiled_B"))

        # Corresponding sample_dir must also match the disambiguated sample_id
        self.assertTrue(dt_b["sample_dir"].endswith(dt_b["sample_id"]))
        self.assertTrue(dp_b["sample_dir"].endswith(dp_b["sample_id"]))

        # 2. Duplicate detection assertion: verify uniqueness validation raises ValueError on collision.
        with self.assertRaises(ValueError) as ctx:
            from unittest.mock import patch
            # Force duplicate sample ID in execution spec planning
            with patch.object(cs, "_order_arms_for_repetition", return_value=[
                ("current", "HEAD", "adaptive", "B", ""),
                ("current", "HEAD", "adaptive", "B", ""),
            ]):
                cs.build_comparative_manifest(
                    runs_dir="/tmp/fake_runs",
                    workloads=["cardiac"],
                    policies=["adaptive"],
                    ranks=[2],
                    device="all",
                    algos=["erad"],
                    order="aba",
                    repetitions=1,
                    scale="small",
                    base_seed=42,
                )
        self.assertIn("Duplicate sample_id detected in planned execution specs", str(ctx.exception))

    def test_aba_multi_baseline_aggregation_preserves_distinct_b_samples(self):
        """Issue #46 AC4: Aggregation keeps every disambiguated B sample without overwrite."""
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            manifest = cs.build_comparative_manifest(
                runs_dir=str(runs_dir),
                workloads=["cardiac"],
                policies=["dynamic_threshold", "dynamic_profiled", "adaptive"],
                ranks=[2],
                device="all",
                algos=["erad"],
                order="aba",
                repetitions=1,
                scale="small",
                base_seed=42,
            )
            timed = [s for s in manifest["samples"] if s["phase"] == "timed"]
            b_samples = [s for s in timed if s["aba_slot"] == "B"]
            self.assertEqual(len(b_samples), 2)
            for idx, sample in enumerate(timed):
                arts = sample["artifacts"]
                wall = 1.0 + 0.25 * idx
                Path(arts["log"]).parent.mkdir(parents=True, exist_ok=True)
                Path(arts["log"]).write_text("ok\n", encoding="utf-8")
                Path(arts["meta_json"]).write_text(json.dumps({"exit_code": 0}) + "\n", encoding="utf-8")
                Path(arts["execution_report"]).write_text(
                    json.dumps({
                        "run": {"wall_s": wall, "balancing_applied": 1, "bytes_migrated": 100, "migration_s": 0.01},
                        "application": {"results": {"Verification": "passed"}},
                    }) + "\n",
                    encoding="utf-8",
                )
            (runs_dir / cs.MANIFEST_JSON_NAME).write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            summary = cs.aggregate_comparative_results(runs_dir)
            self.assertEqual(len(summary["samples"]), 6)
            agg_b = [r for r in summary["samples"] if r["aba_slot"] == "B"]
            self.assertEqual(len(agg_b), 2)
            self.assertNotEqual(agg_b[0]["sample_id"], agg_b[1]["sample_id"])
            self.assertEqual(agg_b[0]["verification_status"], "PASS")
            self.assertEqual(agg_b[1]["verification_status"], "PASS")
            self.assertNotAlmostEqual(agg_b[0]["wall_time_s"], agg_b[1]["wall_time_s"], places=4)

    def test_aba_does_not_drop_multiple_adaptive_or_non_adaptive_arms(self):
        import comparative_summary as cs

        seq_multi_adapt = cs._order_arms_for_repetition(
            [
                ("baseline", "refA", "dynamic_threshold"),
                ("baseline", "refA", "adaptive"),
                ("candidate", "refB", "adaptive"),
            ],
            "aba",
            0,
        )
        # 1 baseline x 2 adaptive arms x 3 slots (A1, B, A2) = 6 slots, none dropped.
        self.assertEqual(len(seq_multi_adapt), 6)
        self.assertEqual({a.variant for a in seq_multi_adapt if a.aba_slot == "B"}, {"baseline", "candidate"})
        self.assertEqual(len({a.pair_name for a in seq_multi_adapt}), 2)

        seq_non_adapt = cs._order_arms_for_repetition(
            [
                ("current", "HEAD", "off"),
                ("current", "HEAD", "dynamic_threshold"),
                ("current", "HEAD", "dynamic_profiled"),
            ],
            "aba",
            0,
        )
        # 1 anchor x 2 target arms x 3 slots = 6 slots, none dropped.
        self.assertEqual(len(seq_non_adapt), 6)
        self.assertEqual({a.policy for a in seq_non_adapt if a.aba_slot == "B"}, {"dynamic_threshold", "dynamic_profiled"})



class TestComparativeAggregation(unittest.TestCase):
    """Tests for artifact parsing and CSV/JSON summary aggregation seam."""

    def _write_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _write_text(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_aggregate_emits_csv_json_and_pairwise_comparisons(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "colab_compare_test"
            manifest = cs.build_comparative_manifest(
                runs_dir=str(runs_dir),
                workloads=["cardiac", "kneighbor"],
                policies=["dynamic_threshold", "adaptive"],
                ranks=[2],
                device="all",
                algos=["erad"],
                order="rotated",
                repetitions=2,
                scale="small",
                base_seed=42,
            )

            for s in manifest["samples"]:
                s_dir = Path(s["sample_dir"])
                s_dir.mkdir(parents=True, exist_ok=True)
                arts = s["artifacts"]
                is_adaptive = s["policy"] == "adaptive"
                wall = 1.2 if is_adaptive else 2.4
                migs = 1 if is_adaptive else 5
                moved = 1024 if is_adaptive else 8192
                mig_s = 0.05 if is_adaptive else 0.40
                rc = 0
                if s["workload"] == "cardiac":
                    exec_rep = {
                        "application": {
                            "results": {
                                "Activated cells": "95.0 %",
                                "Conduction velocity": "0.42 m/s",
                                "Verification": "passed (sequential CPU reference: max |dV| 0.1 mV)",
                            }
                        },
                        "run": {
                            "wall_s": wall,
                            "iterations": 20,
                            "balancing_applied": migs,
                            "bytes_migrated": moved,
                            "migration_s": mig_s,
                        },
                        "intervals": [
                            {"first_iteration": 1, "last_iteration": 10, "wall_s": wall * 0.45},
                            {"first_iteration": 11, "last_iteration": 20, "wall_s": wall * 0.55},
                        ],
                        "balancing": [
                            {"iteration_s_before": wall / 15.0, "iteration_s_after": wall / 20.0},
                        ],
                    }
                    self._write_json(Path(arts["execution_report"]), exec_rep)
                    self._write_text(Path(arts["log"]), "cardiac completed\n")
                else:
                    # kneighbor uses steps.csv + report.csv (no execution_report).
                    peak = 0.08 if is_adaptive else 0.20
                    step_lines = [
                        "iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode",
                        f"0,{wall / 30.0:.6f},compute,0,0.0,gpu_opencl",
                        f"1,{peak:.6f},rebalance,1,0.01,gpu_opencl",
                    ]
                    self._write_text(Path(arts["output_csv"]), "\n".join(step_lines) + "\n")
                    rep_lines = [
                        "#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,balance_attempts,balance_attempts_applied,bytes_moved",
                        f"run,{wall},30,2,2,1,0,3,{migs},{moved}",
                        "#balance,number,iteration,policy,applied,iteration_s_before,iteration_s_after,bytes_moved,migration_s,decision_s,warmup_probe,reason,algorithm,perturbation_factor,seed,contention_adjusted,power_capped,power_budget_watts,throttle_factor",
                        f"balance,1,5,adaptive,1,0.1,0.08,{moved},{mig_s},0.001,0,ok,erad,0.1,42,0,0,0,1.0",
                    ]
                    self._write_text(Path(arts["report_csv"]), "\n".join(rep_lines) + "\n")
                    self._write_text(Path(arts["log"]), "[kneighbor] mode=gpu_opencl\n")

                self._write_json(Path(arts["meta_json"]), {"exit_code": rc, "elapsed_s": wall + 0.1})

            manifest_path = runs_dir / cs.MANIFEST_JSON_NAME
            self._write_json(manifest_path, manifest)

            summary = cs.aggregate_comparative_results(runs_dir)
            csv_path = runs_dir / cs.SUMMARY_CSV_NAME
            json_path = runs_dir / cs.SUMMARY_JSON_NAME
            self.assertTrue(csv_path.is_file())
            self.assertTrue(json_path.is_file())

            with csv_path.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            # 2 workloads * 2 policies * 2 repetitions = 8 timed rows (warm-ups excluded!)
            self.assertEqual(len(rows), 8)
            for col in cs.SUMMARY_CSV_COLUMNS:
                self.assertIn(col, rows[0])

            cardiac_adaptive = next(r for r in rows if r["workload"] == "cardiac" and r["policy"] == "adaptive")
            self.assertAlmostEqual(float(cardiac_adaptive["wall_time_s"]), 1.2, places=5)
            self.assertEqual(int(cardiac_adaptive["migration_count"]), 1)
            self.assertEqual(int(cardiac_adaptive["bytes_moved"]), 1024)
            self.assertAlmostEqual(float(cardiac_adaptive["peak_step_time_s"]), 1.2 / 15.0, places=5)
            self.assertEqual(cardiac_adaptive["verification_status"], "PASS")

            kn_adaptive = next(r for r in rows if r["workload"] == "kneighbor" and r["policy"] == "adaptive")
            self.assertAlmostEqual(float(kn_adaptive["peak_step_time_s"]), 0.08, places=5)
            self.assertEqual(kn_adaptive["verification_status"], "PASS")

            # Verify JSON pairwise comparison: baseline (2.4s) / adaptive (1.2s) = 2.0x
            self.assertEqual(summary["schema_version"], cs.SCHEMA_VERSION)
            self.assertIn("ADR-0002", summary["environment_boundary"])
            pairs = summary["pairwise_comparisons"]
            cardiac_pair = next(p for p in pairs if p["workload"] == "cardiac" and p["baseline_policy"] == "dynamic_threshold")
            self.assertAlmostEqual(cardiac_pair["speedup_vs_baseline"], 2.0, places=4)
            self.assertEqual(cardiac_pair["migration_delta"], -4)
            self.assertEqual(cardiac_pair["bytes_moved_delta"], -7168)

    def test_verification_failure_and_report_csv_fallback(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "fallback_test"
            manifest = cs.build_comparative_manifest(
                runs_dir=str(runs_dir),
                workloads=["his"],
                policies=["off", "adaptive"],
                ranks=[1],
                device="gpu",
                algos=["erad"],
                order="rotated",
                repetitions=1,
                scale="small",
                base_seed=1,
            )
            for s in manifest["samples"]:
                s_dir = Path(s["sample_dir"])
                s_dir.mkdir(parents=True, exist_ok=True)
                arts = s["artifacts"]
                if s["policy"] == "off":
                    # Omit execution_report to test report.csv fallback.
                    rep_lines = [
                        "#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,balance_attempts,balance_attempts_applied,bytes_moved",
                        "run,3.5,60,1,1,0,0,0,0,0",
                    ]
                    self._write_text(Path(arts["report_csv"]), "\n".join(rep_lines) + "\n")
                    self._write_text(Path(arts["log"]), "finished\n")
                    self._write_json(Path(arts["meta_json"]), {"exit_code": 0, "elapsed_s": 3.7})
                else:
                    self._write_text(Path(arts["log"]), "ERROR: Verification failed (NaN detected)\n")
                    self._write_json(Path(arts["meta_json"]), {"exit_code": 1, "elapsed_s": 0.5})

            self._write_json(runs_dir / cs.MANIFEST_JSON_NAME, manifest)
            summary = cs.aggregate_comparative_results(runs_dir)
            by_policy = {s["policy"]: s for s in summary["samples"]}
            self.assertAlmostEqual(by_policy["off"]["wall_time_s"], 3.5, places=5)
            self.assertEqual(by_policy["off"]["verification_status"], "PASS")
            self.assertEqual(by_policy["adaptive"]["verification_status"], "FAIL")
            self.assertEqual(by_policy["adaptive"]["exit_code"], 1)
            self.assertIsNone(by_policy["adaptive"]["migration_count"])
            self.assertIsNone(by_policy["adaptive"]["bytes_moved"])
            self.assertIsNone(by_policy["adaptive"]["migration_time_s"])
            self.assertEqual(len(summary["pairwise_comparisons"]), 1)
            pair = summary["pairwise_comparisons"][0]
            self.assertIsNone(pair["speedup_vs_baseline"])
            self.assertEqual(pair["baseline_pass_count"], 1)
            self.assertEqual(pair["candidate_pass_count"], 0)
            self.assertEqual(pair["candidate_fail_count"], 1)
            self.assertEqual(pair["candidate_wall_n"], 0)

    def test_fail_samples_excluded_from_medians_and_pairwise_stats(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "fail_excl"
            manifest = cs.build_comparative_manifest(
                runs_dir=str(runs_dir),
                workloads=["his"],
                policies=["off", "adaptive"],
                ranks=[1],
                device="gpu",
                algos=["erad"],
                order="rotated",
                repetitions=3,
                scale="small",
                base_seed=1,
            )
            off_times = [2.0, 2.8, 100.0]
            off_exits = [0, 0, 1]
            ad_times = [1.0, 1.4, 0.1]
            ad_exits = [0, 0, 1]
            off_i = 0
            ad_i = 0
            for s in manifest["samples"]:
                if not s["timed"]:
                    continue
                s_dir = Path(s["sample_dir"])
                s_dir.mkdir(parents=True, exist_ok=True)
                arts = s["artifacts"]
                if s["policy"] == "off":
                    wall, rc = off_times[off_i], off_exits[off_i]
                    off_i += 1
                else:
                    wall, rc = ad_times[ad_i], ad_exits[ad_i]
                    ad_i += 1
                self._write_json(Path(arts["meta_json"]), {"exit_code": rc, "elapsed_s": wall})
                self._write_text(Path(arts["log"]), "ok\n" if rc == 0 else "boom\n")
                if rc == 0:
                    self._write_json(Path(arts["execution_report"]), {
                        "run": {"wall_seconds": wall, "balancing_applied": 1, "bytes_migrated": 100, "migration_s": 0.01},
                        "application_results": {"Verification": "PASS"},
                    })

            self._write_json(runs_dir / cs.MANIFEST_JSON_NAME, manifest)
            summary = cs.aggregate_comparative_results(runs_dir)
            pair = summary["pairwise_comparisons"][0]
            self.assertAlmostEqual(pair["baseline_median_wall_s"], 2.4, places=5)
            self.assertAlmostEqual(pair["candidate_median_wall_s"], 1.2, places=5)
            self.assertAlmostEqual(pair["speedup_vs_baseline"], 2.0, places=5)
            self.assertEqual(pair["baseline_pass_count"], 2)
            self.assertEqual(pair["baseline_fail_count"], 1)
            self.assertEqual(pair["baseline_wall_n"], 2)
            self.assertAlmostEqual(pair["baseline_wall_min_s"], 2.0, places=5)
            self.assertAlmostEqual(pair["baseline_wall_max_s"], 2.8, places=5)
            self.assertEqual(pair["candidate_pass_count"], 2)
            self.assertEqual(pair["candidate_fail_count"], 1)
            self.assertEqual(pair["candidate_wall_n"], 2)
            self.assertAlmostEqual(pair["candidate_wall_min_s"], 1.0, places=5)
            self.assertAlmostEqual(pair["candidate_wall_max_s"], 1.4, places=5)
            # Also confirm failed sample kept None for missing migration metrics.
            failed_rows = [r for r in summary["samples"] if r["verification_status"] == "FAIL"]
            self.assertEqual(len(failed_rows), 2)
            for r in failed_rows:
                self.assertIsNone(r["migration_count"])
                self.assertIsNone(r["bytes_moved"])
                self.assertIsNone(r["migration_time_s"])

    def test_summarize_comparative_results_handles_absent_dir(self):
        import comparative_summary as cs

        with tempfile.TemporaryDirectory() as tmp:
            missing = cs.summarize_comparative_results(Path(tmp) / "does_not_exist")
            self.assertFalse(missing["available"])
            self.assertEqual(missing["samples"], [])
            self.assertIn("ADR-0002", missing["environment_boundary"])


class TestComparativeRunnerScript(unittest.TestCase):
    """Tests for colab/run_comparative_benchmarks.sh CLI, dry-run, and mock execution."""

    def test_help_and_invalid_args(self):
        res = subprocess.run(
            ["bash", str(RUNNER_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        for flag in (
            "--dry-run",
            "--workloads",
            "--policies",
            "--ranks",
            "--device",
            "--order",
            "--repetitions",
            "--scale",
            "--baseline-ref",
            "--profiling-file",
        ):
            self.assertIn(flag, res.stdout)
        self.assertIn("ADR-0002", res.stdout)

        bad = subprocess.run(
            ["bash", str(RUNNER_SCRIPT), "--unknown-flag"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)

        missing_val = subprocess.run(
            ["bash", str(RUNNER_SCRIPT), "--baseline-ref"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(missing_val.returncode, 0)

    def test_dry_run_with_baseline_ref_writes_manifest_without_running_mpi(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "dry_runs"
            sentinel = Path(tmp) / "mpi_invoked"
            fake_launcher = Path(tmp) / "fake_mpirun"
            fake_launcher.write_text(f"#!/usr/bin/env bash\ntouch {sentinel}\nexit 99\n", encoding="utf-8")
            fake_launcher.chmod(0o755)

            res = subprocess.run(
                [
                    "bash",
                    str(RUNNER_SCRIPT),
                    "--dry-run",
                    "--runs-dir", str(runs_dir),
                    "--workloads", "his,cardiac,kneighbor",
                    "--policies", "dynamic_threshold,adaptive",
                    "--ranks", "1,2",
                    "--device", "all",
                    "--order", "aba",
                    "--repetitions", "2",
                    "--scale", "small",
                    "--baseline-ref", "4b53488899c8697c257f08fb3b22693da2b4c4ef",
                    "--launcher", str(fake_launcher),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
            self.assertFalse(sentinel.exists(), "Dry-run must not invoke MPI launcher")
            self.assertFalse((runs_dir / "baseline_worktree").exists(), "Dry-run must not create git worktree")
            self.assertIn("[DRY-RUN]", res.stdout)
            self.assertIn("ADR-0002", res.stdout)

            manifest_path = runs_dir / "comparative_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["config"]["baseline_ref"], "4b53488899c8697c257f08fb3b22693da2b4c4ef")
            self.assertEqual(manifest["config"]["order"], "aba")

    def test_mock_execution_runs_warmup_first_and_emits_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            bin_dir = root / "bin"
            ex_dir = root / "examples"
            bin_dir.mkdir()
            (ex_dir / "cardiac_tissue" / "bin").mkdir(parents=True)

            for fake_bin in (bin_dir / "kneighbor", ex_dir / "cardiac_tissue" / "bin" / "cardiac_tissue"):
                fake_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                fake_bin.chmod(0o755)

            order_log = root / "order.log"
            fake_launcher = root / "mock_mpirun.py"
            fake_launcher.write_text(
                f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

args = sys.argv[1:]
with open({str(order_log)!r}, "a", encoding="utf-8") as log:
    log.write(" ".join(args) + "\\n")

def get_opt(flag):
    return args[args.index(flag) + 1] if flag in args else None

binary = next((a for a in args if a.endswith("kneighbor") or a.endswith("cardiac_tissue")), "")
is_adaptive = ("adaptive" in args)
wall = 1.1 if is_adaptive else 2.2
migs = 1 if is_adaptive else 4
moved = 512 if is_adaptive else 4096

exec_rep = get_opt("--execution-report")
if exec_rep:
    Path(exec_rep).parent.mkdir(parents=True, exist_ok=True)
    Path(exec_rep).write_text(json.dumps({{
        "application": {{"results": {{"Verification": "passed", "Conduction velocity": "0.40 m/s"}}}},
        "run": {{"wall_s": wall, "iterations": 20, "balancing_applied": migs, "bytes_migrated": moved, "migration_s": 0.05}},
        "intervals": [{{"first_iteration": 1, "last_iteration": 10, "wall_s": wall * 0.5}}],
    }}), encoding="utf-8")

out_csv = get_opt("--output-csv")
if out_csv:
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    peak = 0.05 if is_adaptive else 0.12
    Path(out_csv).write_text(
        "iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\\n"
        f"0,{{peak:.6f}},rebalance,1,0.01,gpu_opencl\\n",
        encoding="utf-8",
    )

rep_csv = get_opt("--report-csv")
if rep_csv:
    Path(rep_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(rep_csv).write_text(
        "#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,balance_attempts,balance_attempts_applied,bytes_moved\\n"
        f"run,{{wall}},30,2,2,0,0,2,{{migs}},{{moved}}\\n",
        encoding="utf-8",
    )

print("mock run ok")
""",
                encoding="utf-8",
            )
            fake_launcher.chmod(0o755)

            res = subprocess.run(
                [
                    "bash",
                    str(RUNNER_SCRIPT),
                    "--runs-dir", str(runs_dir),
                    "--bin-dir", str(bin_dir),
                    "--examples-dir", str(ex_dir),
                    "--workloads", "cardiac,kneighbor",
                    "--policies", "dynamic_threshold,adaptive",
                    "--ranks", "2",
                    "--device", "all",
                    "--order", "rotated",
                    "--repetitions", "2",
                    "--scale", "small",
                    "--no-telemetry",
                    "--launcher", str(fake_launcher),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)

            calls = order_log.read_text(encoding="utf-8").splitlines()
            # 2 workloads * (1 warmup + 2 reps * 2 policies) = 10 calls
            self.assertEqual(len(calls), 10)
            # First call for each workload must be warm-up (cardiac warmup passes --check 0).
            self.assertIn("cardiac_tissue", calls[0])
            self.assertIn("--check 0", calls[0])

            csv_path = runs_dir / "comparative_summary.csv"
            json_path = runs_dir / "comparative_summary.json"
            self.assertTrue(csv_path.is_file())
            self.assertTrue(json_path.is_file())
            with csv_path.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            # Warm-ups excluded: 2 workloads * 2 policies * 2 reps = 8 rows.
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(r["verification_status"] == "PASS" for r in rows))

    def test_runner_exits_nonzero_on_failed_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            ex_dir = root / "examples"
            runs_dir = root / "runs"
            bin_dir.mkdir()
            (ex_dir / "his" / "bin").mkdir(parents=True)
            his_bin = ex_dir / "his" / "bin" / "his"
            his_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            his_bin.chmod(0o755)

            fake_launcher = root / "fake_mpirun.py"
            fake_launcher.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "if 'adaptive' in sys.argv:\n"
                "    print('forced failure', file=sys.stderr)\n"
                "    sys.exit(2)\n"
                "print('mock ok')\n",
                encoding="utf-8",
            )
            fake_launcher.chmod(0o755)

            res = subprocess.run(
                [
                    "bash",
                    str(RUNNER_SCRIPT),
                    "--runs-dir", str(runs_dir),
                    "--bin-dir", str(bin_dir),
                    "--examples-dir", str(ex_dir),
                    "--workloads", "his",
                    "--policies", "off,adaptive",
                    "--ranks", "1",
                    "--device", "gpu",
                    "--order", "rotated",
                    "--repetitions", "1",
                    "--scale", "small",
                    "--no-telemetry",
                    "--launcher", str(fake_launcher),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0, "Runner must exit non-zero when samples fail")
            self.assertTrue((runs_dir / "comparative_summary.csv").is_file())
            self.assertTrue((runs_dir / "comparative_summary.json").is_file())
            summary = json.loads((runs_dir / "comparative_summary.json").read_text(encoding="utf-8"))
            statuses = {r["policy"]: r["verification_status"] for r in summary["samples"]}
            self.assertEqual(statuses["off"], "PASS")
            self.assertEqual(statuses["adaptive"], "FAIL")


class TestComparativeNotebookWorkflow(unittest.TestCase):
    """Tests for comparative workflow cells in colab/harmony_colab.ipynb."""

    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    @staticmethod
    def _cell_src(cell: dict) -> str:
        src = cell.get("source", "")
        return "".join(src) if isinstance(src, list) else str(src)

    def test_comparative_cells_present_ordered_and_param_forms(self):
        cells = self.notebook.get("cells", [])
        code_cells = [(i, self._cell_src(c)) for i, c in enumerate(cells) if c.get("cell_type") == "code"]
        vtk_viz_idx = next(i for i, s in code_cells if "summarize_vtk_snapshots" in s)

        runner_matches = [(i, s) for i, s in code_cells if "run_comparative_benchmarks.sh" in s and "colab" in s]
        summary_matches = [(i, s) for i, s in code_cells if "summarize_comparative_results" in s]

        self.assertTrue(runner_matches, "Missing comparative runner code cell in notebook")
        self.assertTrue(summary_matches, "Missing comparative summary/plot code cell in notebook")

        r_idx, r_src = runner_matches[0]
        s_idx, s_src = summary_matches[0]
        self.assertGreater(r_idx, vtk_viz_idx, "Comparative runner cell must follow existing notebook cells")
        self.assertGreater(s_idx, r_idx, "Comparative summary cell must follow comparative runner cell")

        for param in (
            "RUN_COMPARATIVE",
            "CMP_WORKLOADS",
            "CMP_POLICIES",
            "CMP_RANKS",
            "CMP_DEVICE",
            "CMP_ORDER",
            "CMP_REPETITIONS",
            "CMP_SCALE",
            "CMP_BASELINE_REF",
            "CMP_DRY_RUN",
        ):
            self.assertIn(param, r_src, f"Missing #@param variable {param}")
        self.assertIn("#@param", r_src)
        self.assertIn("ADR-0002", s_src)

        # Markdown must document heterogeneous GPU+CPU across 1 and 2 MPI ranks and ADR-0002 boundary.
        md_after_vtk = "\n".join(
            self._cell_src(c)
            for i, c in enumerate(cells)
            if i > vtk_viz_idx and c.get("cell_type") == "markdown"
        )
        self.assertIn("ADR-0002", md_after_vtk)
        self.assertIn("1", md_after_vtk)
        self.assertIn("2", md_after_vtk)
        self.assertIn("cannot substitute", md_after_vtk.lower())
        self.assertIn("cardiac", md_after_vtk.lower())
        self.assertIn("adaptive", md_after_vtk.lower())

        # Glossary compliance across new markdown cells (parsed dynamically from GLOSSARY.md).
        avoid_terms = set()
        for line in (REPO_ROOT / "GLOSSARY.md").read_text(encoding="utf-8").splitlines():
            if line.startswith("_Avoid_:"):
                for item in line.split(":", 1)[1].split(","):
                    cleaned = item.strip().lower()
                    if cleaned:
                        avoid_terms.add(cleaned)
        low = md_after_vtk.lower()
        for term in sorted(avoid_terms):
            self.assertNotIn(term, low, f"Prohibited GLOSSARY term '{term}' in comparative notebook section")

    def test_comparative_summary_cell_executes_offline_with_absent_artifacts(self):
        cells = self.notebook.get("cells", [])
        summary_src = next(
            self._cell_src(c)
            for c in cells
            if c.get("cell_type") == "code" and "summarize_comparative_results" in self._cell_src(c)
        )
        with tempfile.TemporaryDirectory() as tmp:
            patched = summary_src.replace('REPO_DIR = "/content/HARMONY"', f'REPO_DIR = {str(REPO_ROOT)!r}')
            patched = patched.replace('RUNS_ROOT = "/content/HARMONY/runs"', f'RUNS_ROOT = {str(Path(tmp) / "runs")!r}')
            ns = {}
            exec(compile(patched, "comparative_summary_cell", "exec"), ns)
            self.assertIn("cmp_summary", ns)
            self.assertFalse(ns["cmp_summary"]["available"])


class TestPaperScaleClusterParity(unittest.TestCase):
    def test_paper_scale_matches_pbs_cluster_parameters_and_passes_profiling_to_adaptive(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "paper_dry"
            fake_launcher = Path(tmp) / "fake_mpirun"
            fake_launcher.write_text("#!/usr/bin/env bash\nexit 99\n", encoding="utf-8")
            fake_launcher.chmod(0o755)
            profile_path = Path(tmp) / "n1.txt"
            profile_path.write_text("max_volume m b\n1048576 1e-9 1e-4\n", encoding="utf-8")

            res = subprocess.run(
                [
                    "bash",
                    str(RUNNER_SCRIPT),
                    "--dry-run",
                    "--runs-dir", str(runs_dir),
                    "--scale", "paper",
                    "--workloads", "his,ocean,lu,map,cardiac",
                    "--policies", "dynamic_threshold,dynamic_profiled,adaptive",
                    "--order", "aba",
                    "--repetitions", "1",
                    "--profiling-file", str(profile_path),
                    "--launcher", str(fake_launcher),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + "\n" + res.stderr)
            manifest = json.loads((runs_dir / "comparative_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["config"]["scale"], "paper")
            self.assertEqual(manifest["config"]["ranks"], [1])
            self.assertEqual(manifest["config"]["stencil_impl"], "harmony")
            self.assertEqual(manifest["config"]["stats_interval"], 0)

            timed = [s for s in manifest["samples"] if s["timed"]]
            by_wp = {(s["workload"], s["policy"]): s["command"] for s in timed}

            his_prof = by_wp[("his", "dynamic_profiled")]
            his_adap = by_wp[("his", "adaptive")]
            his_thr = by_wp[("his", "dynamic_threshold")]
            for cmd in (his_prof, his_adap):
                self.assertIn("--x", cmd)
                self.assertEqual(cmd[cmd.index("--x") + 1], "128")
                self.assertEqual(cmd[cmd.index("--y") + 1], "128")
                self.assertEqual(cmd[cmd.index("--z") + 1], "1280")
                self.assertEqual(cmd[cmd.index("--iterations") + 1], "10000")
                self.assertEqual(cmd[cmd.index("--rebalance-interval") + 1], "1000")
                self.assertEqual(cmd[cmd.index("--balance-warmup") + 1], "10")
                self.assertEqual(cmd[cmd.index("--precision") + 1], "double")
                self.assertEqual(cmd[cmd.index("--gather-final") + 1], "0")
                self.assertEqual(cmd[cmd.index("--cpu-host-cores") + 1], "1")
                self.assertEqual(cmd[cmd.index("--halo-sync") + 1], "overlap")
                self.assertEqual(cmd[cmd.index("--profiling-file") + 1], str(profile_path))
                self.assertNotIn("--stats-interval", cmd)
            self.assertNotIn("--profiling-file", his_thr)

            ocean_cmd = by_wp[("ocean", "adaptive")]
            self.assertEqual(ocean_cmd[ocean_cmd.index("--impl") + 1], "harmony")
            self.assertEqual(ocean_cmd[ocean_cmd.index("--nx") + 1], "8192")
            self.assertEqual(ocean_cmd[ocean_cmd.index("--ny") + 1], "20480")
            self.assertEqual(ocean_cmd[ocean_cmd.index("--iters") + 1], "10000")
            self.assertEqual(ocean_cmd[ocean_cmd.index("--gather") + 1], "0")
            self.assertEqual(ocean_cmd[ocean_cmd.index("--precision") + 1], "double")

            lu_cmd = by_wp[("lu", "adaptive")]
            self.assertEqual(lu_cmd[lu_cmd.index("--iters") + 1], "1000")
            self.assertEqual(lu_cmd[lu_cmd.index("--flop-repeat") + 1], "16")
            self.assertEqual(lu_cmd[lu_cmd.index("--chains") + 1], "4")

            map_cmd = by_wp[("map", "adaptive")]
            self.assertEqual(map_cmd[map_cmd.index("--n") + 1], "167772160")
            self.assertEqual(map_cmd[map_cmd.index("--iters") + 1], "1000")
            self.assertEqual(map_cmd[map_cmd.index("--flop-repeat") + 1], "16")
            self.assertEqual(map_cmd[map_cmd.index("--chains") + 1], "4")

            cardiac_cmd = by_wp[("cardiac", "adaptive")]
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--nx") + 1], "128")
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--ny") + 1], "128")
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--nz") + 1], "384")
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--dx") + 1], "0.02")
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--dt") + 1], "0.05")
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--time") + 1], "5.0")
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--check") + 1], "0")
            self.assertEqual(cardiac_cmd[cardiac_cmd.index("--precision") + 1], "double")


if __name__ == "__main__":
    unittest.main()
