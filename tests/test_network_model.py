"""Hermetic tests for colab/network_model.py (issue #39).

Covers the deterministic Hockney projection model, B/M scope handling,
no-double-count projection logic, halo/rebalance separation, nominal vs
pessimistic variants, loopback reference behavior, no-mutation of measured
samples, and the informational-only asymmetry_ratio contract. No real GPU or
MPI required; all inputs are fixture CSV/JSON written into temp dirs.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "colab"

if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import network_model as nm  # noqa: E402

# Worked-example numbers (independent of implementation):
#   latency_s = latency_us * 1e-6
#   bandwidth_Bps = bandwidth_GBps * 1e9
#   t_hockney = latency_s * M + B / bandwidth_Bps
LANE_10G = {"name": "lan_10g", "latency_us": 150.0, "bandwidth_GBps": 1.25, "asymmetry_ratio": 1.0}
LOOPBACK = {"name": "loopback_reference", "latency_us": 50.0, "bandwidth_GBps": 12.0, "asymmetry_ratio": 1.0}
IB_HDR = {"name": "ib_hdr", "latency_us": 1.3, "bandwidth_GBps": 25.0, "asymmetry_ratio": 1.0}

B_BYTES = 1.25e9  # 1 GB
M_MSGS = 100


def _t_hockney_expected(latency_us, bandwidth_gbps, b, m):
    return (latency_us * 1e-6) * m + b / (bandwidth_gbps * 1e9)


def _write_profiles(path, profiles):
    path.write_text(json.dumps({"schema_version": "1.0", "profiles": profiles}, indent=2), encoding="utf-8")


def _write_samples(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)


class TestProfilesAndFormula(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="nm_slice1_"))
        self.profiles_path = self.td / "cluster_profiles.json"
        _write_profiles(
            self.profiles_path,
            [
                {"name": "loopback_reference", "latency_us": 50.0, "bandwidth_GBps": 12.0, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "assumed reference"},
                {"name": "lan_10g", "latency_us": 150.0, "bandwidth_GBps": 1.25, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "10GbE"},
                {"name": "lan_25g", "latency_us": 100.0, "bandwidth_GBps": 3.125, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "25GbE"},
                {"name": "ib_hdr", "latency_us": 1.3, "bandwidth_GBps": 25.0, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "HDR InfiniBand"},
                {"name": "eth_congested", "latency_us": 500.0, "bandwidth_GBps": 0.5, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "congested Ethernet"},
            ],
        )
        self.profiles = nm.load_profiles(self.profiles_path)

    def test_default_profiles_present(self):
        names = {p["name"] for p in self.profiles}
        for expected in ("loopback_reference", "lan_10g", "lan_25g", "ib_hdr", "eth_congested"):
            self.assertIn(expected, names, f"missing default profile {expected}")
        # loopback_measured is not a default (only filled by same-session MPI ping-pong).
        self.assertNotIn("loopback_measured", names)

    def test_profile_records_required_fields(self):
        for p in self.profiles:
            for key in ("name", "latency_us", "bandwidth_GBps", "asymmetry_ratio", "variant", "notes"):
                self.assertIn(key, p, f"profile {p.get('name')} missing {key}")

    def test_hockney_formula_matches_worked_example(self):
        profile = {**LANE_10G, "variant": "nominal"}
        expected = _t_hockney_expected(150.0, 1.25, B_BYTES, M_MSGS)
        self.assertAlmostEqual(nm.t_hockney(B_BYTES, M_MSGS, profile), expected, places=9)

    def test_hockney_deterministic_no_jitter(self):
        profile = {**LANE_10G, "variant": "nominal"}
        vals = [nm.t_hockney(B_BYTES, M_MSGS, profile) for _ in range(50)]
        self.assertTrue(all(v == vals[0] for v in vals), "Hockney must be deterministic (no jitter)")

    def test_hockney_scales_linearly_with_messages_and_bytes(self):
        profile = {**LOOPBACK, "variant": "nominal"}
        t1 = nm.t_hockney(B_BYTES, M_MSGS, profile)
        t2 = nm.t_hockney(2 * B_BYTES, 2 * M_MSGS, profile)
        self.assertAlmostEqual(t2, 2 * t1, places=9)

    def test_asymmetry_ratio_informational_only_does_not_multiply(self):
        profile_a = {**LANE_10G, "asymmetry_ratio": 1.0, "variant": "nominal"}
        profile_b = {**LANE_10G, "asymmetry_ratio": 3.0, "variant": "nominal"}
        self.assertAlmostEqual(
            nm.t_hockney(B_BYTES, M_MSGS, profile_a),
            nm.t_hockney(B_BYTES, M_MSGS, profile_b),
            places=9,
            msg="asymmetry_ratio must not multiply t_hockney in v1 (informational-only)",
        )

    def test_load_profiles_returns_list_of_dicts(self):
        self.assertIsInstance(self.profiles, list)
        self.assertGreaterEqual(len(self.profiles), 5)
        for p in self.profiles:
            self.assertIsInstance(p, dict)


class TestScope(unittest.TestCase):
    def setUp(self):
        self.profile = {**LANE_10G, "variant": "nominal"}
        self.reference = {**LOOPBACK, "variant": "nominal"}

    def _project(self, sample):
        return nm.project_sample(sample, self.profile, self.reference)

    def test_per_rank_critical_path_default(self):
        row = self._project({"sample_id": "s1", "bytes_per_rank": B_BYTES, "messages_per_rank": M_MSGS})
        self.assertEqual(row["comm_scope"], "per_rank_critical_path")
        self.assertEqual(row["bytes_unknown"], "false")
        self.assertEqual(row["messages_unknown"], "false")
        self.assertEqual(row["modeled_parametric"], "false")
        self.assertAlmostEqual(float(row["B_used"]), B_BYTES)
        self.assertAlmostEqual(float(row["M_used"]), M_MSGS)
        self.assertAlmostEqual(float(row["t_hockney_s"]), _t_hockney_expected(150.0, 1.25, B_BYTES, M_MSGS))

    def test_global_conversion_marked_global_estimated(self):
        row = self._project({"sample_id": "s2", "B_global": 2 * B_BYTES, "M_global": 2 * M_MSGS, "P_comm": 2})
        self.assertEqual(row["comm_scope"], "global_estimated")
        self.assertAlmostEqual(float(row["B_used"]), B_BYTES)
        self.assertAlmostEqual(float(row["M_used"]), M_MSGS)
        self.assertIn("P_comm", row["b_m_assumption"])
        self.assertAlmostEqual(float(row["t_hockney_s"]), _t_hockney_expected(150.0, 1.25, B_BYTES, M_MSGS))

    def test_explicit_bytes_unknown_is_not_invented(self):
        row = self._project({"sample_id": "s3", "bytes_unknown": "true", "messages_unknown": "true"})
        self.assertEqual(row["comm_scope"], "unknown")
        self.assertEqual(row["bytes_unknown"], "true")
        self.assertEqual(row["messages_unknown"], "true")
        self.assertEqual(row["modeled_parametric"], "true")
        self.assertEqual(row["B_used"], "")
        self.assertEqual(row["M_used"], "")
        self.assertEqual(row["t_hockney_s"], "")
        self.assertIn("parametric", row["notes"].lower())

    def test_no_b_m_source_is_unknown_parametric(self):
        row = self._project({"sample_id": "s4", "wall_real_s": "10.0"})
        self.assertEqual(row["comm_scope"], "unknown")
        self.assertEqual(row["modeled_parametric"], "true")
        self.assertEqual(row["t_hockney_s"], "")

    def test_halo_plus_rebalance_derived_when_no_per_rank(self):
        row = self._project({
            "sample_id": "s5",
            "B_halo_fixed": 1e8, "M_halo_fixed": 10,
            "bytes_moved_total": 2e8, "M_rebalance": 20,
        })
        self.assertEqual(row["B_halo_fixed"], "100000000.0")
        self.assertEqual(row["M_halo_fixed"], "10.0")
        self.assertEqual(row["B_rebalance"], "200000000.0")
        self.assertEqual(row["M_rebalance"], "20.0")
        self.assertEqual(row["comm_scope"], "per_rank_critical_path")
        self.assertAlmostEqual(float(row["B_used"]), 3e8)
        self.assertAlmostEqual(float(row["M_used"]), 30)


class TestProjection(unittest.TestCase):
    def setUp(self):
        self.loopback = {**LOOPBACK, "variant": "nominal"}
        self.lan10g = {**LANE_10G, "variant": "nominal"}
        self.ibhdr = {**IB_HDR, "variant": "nominal"}
        self.base_sample = {
            "sample_id": "s1",
            "bytes_per_rank": B_BYTES,
            "messages_per_rank": M_MSGS,
            "wall_real_s": "10.0",
        }

    def _t_ref(self):
        return _t_hockney_expected(50.0, 12.0, B_BYTES, M_MSGS)

    def test_loopback_reference_increment_is_zero(self):
        row = nm.project_sample(self.base_sample, self.loopback, self.loopback)
        self.assertEqual(row["projection_kind"], "incremental_no_overlap_model")
        self.assertAlmostEqual(float(row["t_delta_raw_s"]), 0.0)
        self.assertAlmostEqual(float(row["t_projected_incremental_s"]), 0.0)
        self.assertEqual(row["clamped_to_zero"], "false")
        # wall_real_s preserved intact (measured_real)
        self.assertEqual(row["wall_real_s"], "10.0")

    def test_slower_profile_incremental_positive_delta(self):
        row = nm.project_sample(self.base_sample, self.lan10g, self.loopback)
        t_ref = self._t_ref()
        t_comm = _t_hockney_expected(150.0, 1.25, B_BYTES, M_MSGS)
        self.assertAlmostEqual(float(row["t_delta_raw_s"]), t_comm - t_ref)
        self.assertAlmostEqual(float(row["t_projected_incremental_s"]), t_comm - t_ref)
        self.assertEqual(row["clamped_to_zero"], "false")
        self.assertEqual(row["projection_kind"], "incremental_no_overlap_model")

    def test_faster_profile_is_clamped_to_zero(self):
        row = nm.project_sample(self.base_sample, self.ibhdr, self.loopback)
        t_ref = self._t_ref()
        t_comm = _t_hockney_expected(1.3, 25.0, B_BYTES, M_MSGS)
        self.assertAlmostEqual(float(row["t_delta_raw_s"]), t_comm - t_ref)
        self.assertTrue(float(row["t_delta_raw_s"]) < 0)
        self.assertAlmostEqual(float(row["t_projected_incremental_s"]), 0.0)
        self.assertEqual(row["clamped_to_zero"], "true")
        self.assertEqual(row["projection_kind"], "incremental_no_overlap_model")

    def test_subtraction_when_local_comm_measured(self):
        sample = dict(self.base_sample)
        sample["comm_measured_local_s"] = "2.0"
        row = nm.project_sample(sample, self.lan10g, self.loopback)
        t_comm = _t_hockney_expected(150.0, 1.25, B_BYTES, M_MSGS)
        expected_projected = 10.0 - 2.0 + t_comm
        self.assertEqual(row["projection_kind"], "substitution_measured_local_comm")
        self.assertAlmostEqual(float(row["t_projected_s"]), expected_projected)
        self.assertAlmostEqual(float(row["t_delta_raw_s"]), t_comm - 2.0)
        self.assertEqual(row["clamped_to_zero"], "false")
        # wall_real_s untouched
        self.assertEqual(row["wall_real_s"], "10.0")
        self.assertEqual(row["comm_measured_local_s"], "2.0")

    def test_wall_real_s_never_mutated_in_incremental_mode(self):
        row = nm.project_sample(self.base_sample, self.lan10g, self.loopback)
        self.assertEqual(row["wall_real_s"], "10.0")
        self.assertEqual(row["t_projected_s"], "")  # not applicable in incremental mode

    def test_t_delta_raw_s_signed_recorded(self):
        row = nm.project_sample(self.base_sample, self.lan10g, self.loopback)
        self.assertAlmostEqual(float(row["t_delta_raw_s"]),
                               _t_hockney_expected(150.0, 1.25, B_BYTES, M_MSGS) - self._t_ref())

    def test_migration_time_s_not_aliased_to_comm_measured_local_s(self):
        sample = dict(self.base_sample)
        sample["migration_time_s"] = "0.5"
        row = nm.project_sample(sample, self.lan10g, self.loopback)
        self.assertEqual(row["projection_kind"], "incremental_no_overlap_model")
        self.assertEqual(row["comm_measured_local_s"], "")

    def test_unknown_bm_on_reference_does_not_emit_zero_increment(self):
        sample = {"sample_id": "s_unk", "wall_real_s": "10.0"}
        row = nm.project_sample(sample, self.loopback, self.loopback)
        self.assertEqual(row["modeled_parametric"], "true")
        self.assertEqual(row["t_projected_incremental_s"], "")


class TestVariantsAndLabels(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp(prefix="nm_slice4_"))
        self.profiles_path = self.td / "cluster_profiles.json"
        _write_profiles(
            self.profiles_path,
            [
                {"name": "loopback_reference", "latency_us": 50.0, "bandwidth_GBps": 12.0, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "ref"},
                {"name": "lan_10g", "latency_us": 150.0, "bandwidth_GBps": 1.25, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "10G nominal"},
                {"name": "lan_10g_pessimistic", "latency_us": 300.0, "bandwidth_GBps": 0.8, "asymmetry_ratio": 1.5, "variant": "pessimistic", "notes": "10G pessimistic"},
                {"name": "ib_hdr", "latency_us": 1.3, "bandwidth_GBps": 25.0, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "HDR nominal"},
                {"name": "ib_hdr_pessimistic", "latency_us": 5.0, "bandwidth_GBps": 10.0, "asymmetry_ratio": 1.5, "variant": "pessimistic", "notes": "HDR pessimistic"},
            ],
        )
        self.profiles = nm.load_profiles(self.profiles_path)
        self.by_name = {p["name"]: p for p in self.profiles}
        self.sample = {
            "sample_id": "s1",
            "bytes_per_rank": B_BYTES,
            "messages_per_rank": M_MSGS,
            "wall_real_s": "10.0",
        }

    def test_pessimistic_variant_slower_than_nominal(self):
        for net in ("lan_10g", "ib_hdr"):
            nom = nm.t_hockney(B_BYTES, M_MSGS, self.by_name[net])
            pes = nm.t_hockney(B_BYTES, M_MSGS, self.by_name[f"{net}_pessimistic"])
            self.assertGreater(pes, nom, f"{net} pessimistic should project slower than nominal")

    def test_cli_output_rows_labeled_modeled_with_feedback_bias_note(self):
        samples = self.td / "comparative_samples.csv"
        out = self.td / "network_projections.csv"
        _write_samples(samples, [self.sample], ["sample_id", "bytes_per_rank", "messages_per_rank", "wall_real_s"])
        rc = nm.main(argv=["--samples", str(samples), "--profiles", str(self.profiles_path), "--output", str(out)])
        self.assertEqual(rc, 0)
        with open(out, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertGreaterEqual(len(rows), 5)  # 1 sample x >=5 profiles
        for r in rows:
            self.assertEqual(r["value_domain"], "modeled")
            self.assertEqual(r["asymmetry_ratio_applies_to_hockney"], "false")
            self.assertTrue(r["feedback_bias_note"], "feedback bias note must be non-empty")
            self.assertIn("Mode A feedback bias", r["feedback_bias_note"])

    def test_cli_one_row_per_sample_times_profile(self):
        samples = self.td / "comparative_samples.csv"
        out = self.td / "network_projections.csv"
        _write_samples(samples, [self.sample], ["sample_id", "bytes_per_rank", "messages_per_rank", "wall_real_s"])
        nm.main(argv=["--samples", str(samples), "--profiles", str(self.profiles_path), "--output", str(out)])
        with open(out, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), len(self.profiles))  # 1 sample x N profiles
        seen = {r["profile_name"] for r in rows}
        self.assertEqual(seen, set(self.by_name.keys()))

    def test_no_mutation_of_input_samples(self):
        samples = self.td / "comparative_samples.csv"
        out = self.td / "network_projections.csv"
        before = "sample_id,wall_real_s\ns1,10.0\ns2,20.0\n"
        _write_profiles(self.profiles_path, [
            {"name": "loopback_reference", "latency_us": 50.0, "bandwidth_GBps": 12.0, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "ref"},
            {"name": "lan_10g", "latency_us": 150.0, "bandwidth_GBps": 1.25, "asymmetry_ratio": 1.0, "variant": "nominal", "notes": "10G"},
        ])
        samples.write_text(before, encoding="utf-8")
        nm.main(argv=["--samples", str(samples), "--profiles", str(self.profiles_path), "--output", str(out)])
        self.assertEqual(samples.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
