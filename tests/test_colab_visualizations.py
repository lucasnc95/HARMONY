"""Deterministic offline unit tests for Colab Pre-Cluster Validation visualization helpers."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import csv
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COLAB_DIR = os.path.join(REPO_ROOT, "colab")
if COLAB_DIR not in sys.path:
    sys.path.insert(0, COLAB_DIR)

try:
    import visualize_validation as vv
except ImportError:
    vv = None


class TestVisualizeValidationBenchmarks(unittest.TestCase):
    """Tests for RUNS_DIR discovery and Phase 3 erad vs. hwtopolb CSV summaries."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_colab_viz_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_module_importable_with_adr0002_boundary(self):
        self.assertIsNotNone(vv, "colab/visualize_validation.py must be importable")
        self.assertIn("ADR-0002", vv.ADR_0002_BOUNDARY_NOTE)
        self.assertIn("single-node", vv.ADR_0002_BOUNDARY_NOTE.lower())
        self.assertIn("cannot substitute", vv.ADR_0002_BOUNDARY_NOTE.lower())

    def test_find_latest_runs_dir_handles_missing_and_sorted(self):
        self.assertIsNotNone(vv)
        self.assertIsNone(vv.find_latest_runs_dir(self.tmpdir / "nonexistent"))
        self.assertIsNone(vv.find_latest_runs_dir(self.tmpdir))

        (self.tmpdir / "colab_20261218_100000").mkdir()
        (self.tmpdir / "colab_20261218_120000").mkdir()
        (self.tmpdir / "other_dir").mkdir()
        latest = vv.find_latest_runs_dir(self.tmpdir)
        self.assertEqual(latest, self.tmpdir / "colab_20261218_120000")

    def test_summarize_phase3_benchmarks_erad_vs_hwtopolb(self):
        self.assertIsNotNone(vv)
        run_dir = self.tmpdir / "colab_20261218_120000"
        run_dir.mkdir()

        # Worked example for kneighbor erad vs hwtopolb
        (run_dir / "kneighbor_erad.csv").write_text(
            "iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\n"
            "0,0.020,compute,0,0.000,gpu_opencl\n"
            "1,0.030,rebalance,1,0.005,gpu_opencl\n"
            "2,0.010,compute,0,0.000,gpu_opencl\n",
            encoding="utf-8",
        )
        (run_dir / "kneighbor_erad_report.csv").write_text(
            "#run,wall_s,iterations,mpi_processes,devices,balance_attempts,balance_applied,bytes_moved\n"
            "run,0.060,3,2,2,1,1,4096\n"
            "#device,index,rank,type,name,elements,compute_s,transfer_s,idle_s\n"
            "device,0,0,GPU,Tesla T4,30000,0.040,0.005,0.015\n"
            "device,1,1,GPU,Tesla T4,20000,0.030,0.005,0.025\n",
            encoding="utf-8",
        )
        (run_dir / "kneighbor_hwtopolb.csv").write_text(
            "iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\n"
            "0,0.015,compute,0,0.000,gpu_opencl\n"
            "1,0.010,rebalance,1,0.004,gpu_opencl\n"
            "2,0.010,rebalance,1,0.002,gpu_opencl\n",
            encoding="utf-8",
        )
        (run_dir / "kneighbor_hwtopolb_report.csv").write_text(
            "#run,wall_s,iterations,mpi_processes,devices,balance_attempts,balance_applied,bytes_moved\n"
            "run,0.035,3,2,2,2,2,8192\n"
            "#device,index,rank,type,name,elements,compute_s,transfer_s,idle_s\n"
            "device,0,0,GPU,Tesla T4,26000,0.028,0.004,0.003\n"
            "device,1,1,GPU,Tesla T4,24000,0.026,0.004,0.005\n",
            encoding="utf-8",
        )

        summary = vv.summarize_phase3_benchmarks(run_dir, use_super_job_analyzer=True)
        self.assertTrue(summary["present"])
        kn = summary["benchmarks"]["kneighbor"]
        erad = kn["algorithms"]["erad"]
        hw = kn["algorithms"]["hwtopolb"]

        self.assertEqual(erad["step_count"], 3)
        self.assertAlmostEqual(erad["mean_step_time_s"], 0.020, places=6)
        self.assertAlmostEqual(erad["total_step_time_s"], 0.060, places=6)
        self.assertEqual(erad["rebalance_count"], 1)
        self.assertEqual(erad["rebalance_iterations"], [1])
        self.assertAlmostEqual(erad["avg_rebalance_gain_s"], 0.005, places=6)
        # Element imbalance: max(30000, 20000) / mean(25000) = 1.2
        self.assertAlmostEqual(erad["element_imbalance_ratio"], 1.2, places=6)
        # Compute imbalance: max(0.040, 0.030) / mean(0.035) = 0.040 / 0.035
        self.assertAlmostEqual(erad["compute_imbalance_ratio"], 0.040 / 0.035, places=6)

        self.assertEqual(hw["rebalance_count"], 2)
        self.assertEqual(hw["rebalance_iterations"], [1, 2])
        self.assertAlmostEqual(hw["element_imbalance_ratio"], 26000 / 25000, places=6)
        self.assertEqual(hw["bytes_moved"], 8192)
        self.assertIn("super_job_summary", summary)
        self.assertGreaterEqual(len(summary["super_job_summary"]), 2)
        for artifact in ("super_matrix_summary.csv", "super_matrix_paired.csv", "SUPER_JOB_REPORT.md"):
            self.assertFalse(
                (run_dir / artifact).exists(),
                f"Read-path summarize_phase3_benchmarks must not write {artifact} into run_dir",
            )

    def test_summarize_phase3_benchmarks_missing_dir_graceful(self):
        self.assertIsNotNone(vv)
        summary = vv.summarize_phase3_benchmarks(self.tmpdir / "absent")
        self.assertFalse(summary["present"])
        self.assertEqual(summary["benchmarks"], {})


class TestVisualizeValidationTelemetry(unittest.TestCase):
    """Tests for GPU hardware telemetry parsing and clocks_throttle_reasons.active highlighting."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_colab_tel_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_summarize_telemetry_parses_metrics_and_highlights_throttling(self):
        tel_log = self.tmpdir / "hardware_telemetry.log"
        tel_log.write_text(
            "# [telemetry] phase=phase3 timestamp=2026-12-18T12:00:00Z\n"
            "colab-gpu, 0, 2026/12/18 12:00:00.100, Tesla T4, 58, 40, 1590, 5000, 35.5, 0x0000000000000001\n"
            "# [compute-apps] host=colab-gpu rank=0 shared_workload=none\n"
            "colab-gpu, 0, 2026/12/18 12:00:01.100, Tesla T4, 79, 98, 1290, 5000, 68.0, SwThermalSlowdown\n"
            "colab-gpu, 0, 2026/12/18 12:00:02.100, Tesla T4, 82, 99, 1140, 5000, 70.5, 0x0000000000000020\n"
            "colab-gpu, 0, 2026/12/18 12:00:03.100, Tesla T4, 64, 15, 1590, 5000, 30.0, None\n"
            "colab-gpu, 0, 2026-12-18 12:00:04, placeholder, N/A, N/A, N/A, N/A, N/A, [N/A] (nvidia-smi query failed)\n",
            encoding="utf-8",
        )

        summary = vv.summarize_telemetry(tel_log)
        self.assertTrue(summary["present"])
        self.assertEqual(summary["sample_count"], 4)
        self.assertEqual(summary["unavailable_count"], 1)
        self.assertTrue(summary["throttling_detected"])
        self.assertEqual(summary["throttled_sample_count"], 2)
        self.assertEqual(summary["throttled_indices"], [1, 2])
        self.assertEqual(summary["active_throttle_reasons"], ["SwThermalSlowdown", "0x0000000000000020"])
        self.assertEqual(summary["temperature_range_c"], (58, 82))
        self.assertEqual(summary["utilization_range_pct"], (15, 99))
        self.assertEqual(summary["graphics_clock_range_mhz"], (1140, 1590))
        self.assertEqual(summary["memory_clock_range_mhz"], (5000, 5000))
        self.assertAlmostEqual(summary["power_draw_range_w"][0], 30.0, places=3)
        self.assertAlmostEqual(summary["power_draw_range_w"][1], 70.5, places=3)

        samples = summary["samples"]
        self.assertFalse(samples[0]["is_throttled"])
        self.assertTrue(samples[1]["is_throttled"])
        self.assertEqual(samples[1]["clocks_throttle_reasons_active"], "SwThermalSlowdown")
        self.assertTrue(samples[2]["is_throttled"])
        self.assertFalse(samples[3]["is_throttled"])

    def test_summarize_telemetry_missing_or_empty_graceful(self):
        missing = vv.summarize_telemetry(self.tmpdir / "missing.log")
        self.assertFalse(missing["present"])
        self.assertEqual(missing["sample_count"], 0)
        self.assertFalse(missing["throttling_detected"])
        self.assertEqual(missing["samples"], [])

        empty_log = self.tmpdir / "hardware_telemetry.log"
        empty_log.write_text("# [telemetry-unavailable] reason=probe_script_missing\n", encoding="utf-8")
        unavail = vv.summarize_telemetry(empty_log)
        self.assertTrue(unavail["present"])
        self.assertEqual(unavail["sample_count"], 0)
        self.assertEqual(unavail["unavailable_count"], 1)
        self.assertFalse(unavail["throttling_detected"])

    def test_cli_inspect_telemetry_warns_when_unavailable(self):
        empty_log = self.tmpdir / "hardware_telemetry.log"
        empty_log.write_text("# [telemetry-unavailable] reason=probe_script_missing\n", encoding="utf-8")
        proc = subprocess.run(
            ["python3", str(Path(__file__).resolve().parent.parent / "colab" / "visualize_validation.py"),
             "--inspect-telemetry", str(empty_log)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        lines = proc.stdout.splitlines()
        self.assertEqual(lines[0], "0")
        self.assertEqual(lines[1], "false")
        self.assertEqual(lines[2], "[]")
        self.assertIn("WARNING: Telemetry unavailable", lines[3])


class TestVisualizeValidationHardwareProfile(unittest.TestCase):
    """Tests for topo_probe JSON and migration_profiler summary helpers."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_colab_hw_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_summarize_hardware_profile_parses_topo_probe_and_migration(self):
        (self.tmpdir / "topo_probe_measured.json").write_text(
            json.dumps({
                "synthetic": False,
                "pcie_latency_ns": [1200.0, 1400.0],
                "pcie_bandwidth_gbps": [14.0, 12.0],
                "mpi_latency_ns": [0.0, 400.0, 440.0, 0.0],
                "mpi_bandwidth_gbps": [0.0, 10.0, 8.0, 0.0],
            }),
            encoding="utf-8",
        )
        (self.tmpdir / "migration_profile.txt").write_text(
            "Max_Volume_Bytes\tm_TempoPorByte\tb_Latencia\n"
            "4096\t2.0e-09\t1.0e-05\n"
            "1048576\t1.0e-10\t2.0e-05\n",
            encoding="utf-8",
        )

        profile = vv.summarize_hardware_profile(self.tmpdir)
        self.assertTrue(profile["present"])
        tp = profile["topo_probe"]
        self.assertTrue(tp["present"])
        self.assertFalse(tp["synthetic"])
        self.assertEqual(tp["mpi_rank_count"], 2)
        self.assertEqual(tp["mpi_latency_matrix"], [[0.0, 400.0], [440.0, 0.0]])
        self.assertEqual(tp["mpi_bandwidth_matrix"], [[0.0, 10.0], [8.0, 0.0]])
        self.assertAlmostEqual(tp["pcie_latency_mean_ns"], 1300.0, places=4)
        self.assertAlmostEqual(tp["pcie_bandwidth_mean_gbps"], 13.0, places=4)
        self.assertAlmostEqual(tp["mpi_offdiag_latency_mean_ns"], 420.0, places=4)
        self.assertAlmostEqual(tp["mpi_offdiag_bandwidth_mean_gbps"], 9.0, places=4)

        mig = profile["migration_profile"]
        self.assertTrue(mig["present"])
        self.assertEqual(len(mig["segments"]), 2)
        seg0 = mig["segments"][0]
        self.assertEqual(seg0["max_volume_bytes"], 4096)
        self.assertAlmostEqual(seg0["m_time_per_byte_s"], 2.0e-09, places=14)
        self.assertAlmostEqual(seg0["b_latency_s"], 1.0e-05, places=12)
        # estimated_time_s = 1.0e-05 + 2.0e-09 * 4096 = 1.8192e-05
        self.assertAlmostEqual(seg0["estimated_time_s"], 1.0e-05 + 2.0e-09 * 4096, places=12)
        # effective bandwidth = 1 / (2.0e-09 * 1e9) = 0.5 GB/s
        self.assertAlmostEqual(seg0["effective_bandwidth_gbps"], 0.5, places=6)

    def test_summarize_hardware_profile_handles_missing_files_gracefully(self):
        empty_profile = vv.summarize_hardware_profile(self.tmpdir)
        self.assertFalse(empty_profile["present"])
        self.assertFalse(empty_profile["topo_probe"]["present"])
        self.assertFalse(empty_profile["migration_profile"]["present"])

        (self.tmpdir / "topo_probe_measured.json").write_text("{bad json", encoding="utf-8")
        corrupt_profile = vv.summarize_hardware_profile(self.tmpdir)
        self.assertFalse(corrupt_profile["topo_probe"]["present"])
        self.assertIsNotNone(corrupt_profile["topo_probe"].get("error"))

        for bad_payload in (
            {"pcie_latency_ns": ["not-a-float"]},
            {"mpi_latency_ns": [None]},
            {"pcie_bandwidth_gbps": 42},
        ):
            with self.subTest(payload=bad_payload):
                (self.tmpdir / "topo_probe_measured.json").write_text(
                    json.dumps(bad_payload),
                    encoding="utf-8",
                )
                malformed = vv.parse_topo_probe_json(self.tmpdir / "topo_probe_measured.json")
                self.assertFalse(malformed["present"])
                self.assertIsNotNone(malformed.get("error"))


class TestVisualizeValidationVtk(unittest.TestCase):
    """Tests for ASCII and BINARY legacy VTK STRUCTURED_POINTS parsing and 2D slice summaries."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_colab_vtk_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_parse_ascii_vtk_and_extract_2d_slice(self):
        # 3x2x2 grid (nx=3, ny=2, nz=2 => 12 points; g = x + 3*(y + 2*z))
        # z=0: y=0 -> [0,1,2], y=1 -> [3,4,5]
        # z=1: y=0 -> [6,7,8], y=1 -> [9,10,11]
        vtk_path = self.tmpdir / "his_0001.vtk"
        vtk_path.write_text(
            "# vtk DataFile Version 3.0\n"
            "HARMONY HIS, iteration 10\n"
            "ASCII\n"
            "DATASET STRUCTURED_POINTS\n"
            "DIMENSIONS 3 2 2\n"
            "ORIGIN 0 0 0\n"
            "SPACING 0.1 0.1 0.1\n"
            "POINT_DATA 12\n"
            "SCALARS A_antigen float 1\n"
            "LOOKUP_TABLE default\n"
            "0.0 1.0 2.0 3.0 4.0 5.0\n"
            "6.0 7.0 8.0 9.0 10.0 11.0\n"
            "SCALARS device int 1\n"
            "LOOKUP_TABLE default\n"
            "0 0 0 0 0 0 1 1 1 1 1 1\n",
            encoding="utf-8",
        )

        parsed = vv.parse_vtk_structured_points(vtk_path)
        self.assertTrue(parsed["present"])
        self.assertEqual(parsed["format"], "ASCII")
        self.assertEqual(parsed["title"], "HARMONY HIS, iteration 10")
        self.assertEqual(parsed["dimensions"], (3, 2, 2))
        self.assertEqual(parsed["point_count"], 12)
        self.assertEqual(list(parsed["fields"].keys()), ["A_antigen", "device"])
        self.assertEqual(parsed["fields"]["device"]["values"], [0]*6 + [1]*6)

        # Mid-plane z = 2 // 2 = 1 => y=0: [6,7,8], y=1: [9,10,11]
        z_slice = vv.extract_vtk_slice(parsed, field_name="A_antigen", axis="z")
        self.assertEqual(z_slice["axis"], "z")
        self.assertEqual(z_slice["slice_index"], 1)
        self.assertEqual(z_slice["grid"], [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]])
        self.assertAlmostEqual(z_slice["min"], 6.0, places=6)
        self.assertAlmostEqual(z_slice["max"], 11.0, places=6)
        self.assertAlmostEqual(z_slice["mean"], 8.5, places=6)

        # x=0 slice across z (rows=nz=2) and y (cols=ny=2) => [[0, 3], [6, 9]]
        x_slice = vv.extract_vtk_slice(parsed, field_name="A_antigen", axis="x", index=0)
        self.assertEqual(x_slice["grid"], [[0.0, 3.0], [6.0, 9.0]])

    def test_parse_binary_vtk_matches_examples_writer(self):
        vtk_path = self.tmpdir / "tissue_0000.vtk"
        vm_vals = [-85.0, -20.0, 15.0, 20.0]
        dev_vals = [0, 0, 1, 1]
        header = (
            b"# vtk DataFile Version 3.0\n"
            b"HARMONY cardiac tissue, t = 1 ms (step 1)\n"
            b"BINARY\n"
            b"DATASET STRUCTURED_POINTS\n"
            b"DIMENSIONS 2 2 1\n"
            b"ORIGIN 0 0 0\n"
            b"SPACING 0.1 0.1 0.1\n"
            b"POINT_DATA 4\n"
        )
        vm_hdr = b"SCALARS Vm float 1\nLOOKUP_TABLE default\n"
        vm_bytes = struct.pack(">4f", *vm_vals) + b"\n"
        dev_hdr = b"SCALARS device int 1\nLOOKUP_TABLE default\n"
        dev_bytes = struct.pack(">4i", *dev_vals) + b"\n"
        vtk_path.write_bytes(header + vm_hdr + vm_bytes + dev_hdr + dev_bytes)

        parsed = vv.parse_vtk_structured_points(vtk_path)
        self.assertTrue(parsed["present"])
        self.assertEqual(parsed["format"], "BINARY")
        self.assertEqual(parsed["dimensions"], (2, 2, 1))
        self.assertEqual(parsed["fields"]["Vm"]["values"], vm_vals)
        self.assertEqual(parsed["fields"]["device"]["values"], dev_vals)

        z_slice = vv.extract_vtk_slice(parsed, field_name="Vm", axis="z", index=0)
        self.assertEqual(z_slice["grid"], [[-85.0, -20.0], [15.0, 20.0]])

    def test_parse_vtk_rejects_unsupported_scalar_type(self):
        for fmt, payload in (
            ("BINARY", b"\x00\x01\x00\x02\x00\x03\x00\x04\n"),
            ("ASCII", b"1 2 3 4\n"),
        ):
            with self.subTest(format=fmt):
                vtk_path = self.tmpdir / f"bad_type_{fmt.lower()}.vtk"
                vtk_path.write_bytes(
                    b"# vtk DataFile Version 3.0\n"
                    b"Unsupported scalar type test\n"
                    + fmt.encode("ascii") + b"\n"
                    b"DATASET STRUCTURED_POINTS\n"
                    b"DIMENSIONS 2 2 1\n"
                    b"ORIGIN 0 0 0\n"
                    b"SPACING 1 1 1\n"
                    b"POINT_DATA 4\n"
                    b"SCALARS weird_field unsupported_dtype 1\n"
                    b"LOOKUP_TABLE default\n"
                    + payload
                )
                parsed = vv.parse_vtk_structured_points(vtk_path)
                self.assertFalse(parsed["present"])
                self.assertIn("Unsupported VTK scalar type", parsed.get("error", ""))

    def test_extract_vtk_slice_handles_multicomponent_and_rejects_truncated_buffers(self):
        multi_comp_vtk = {
            "dimensions": (2, 2, 1),
            "fields": {
                "vec2": {
                    "type": "float",
                    "components": 2,
                    "values": [10.0, 99.0, 20.0, 88.0, 30.0, 77.0, 40.0, 66.0],
                }
            },
        }
        sl = vv.extract_vtk_slice(multi_comp_vtk, field_name="vec2", axis="z", index=0)
        self.assertEqual(sl["grid"], [[10.0, 20.0], [30.0, 40.0]])
        self.assertAlmostEqual(sl["min"], 10.0)
        self.assertAlmostEqual(sl["max"], 40.0)

        truncated_single = {
            "dimensions": (2, 2, 1),
            "fields": {"Vm": {"type": "float", "components": 1, "values": [1.0, 2.0, 3.0]}},
        }
        with self.assertRaises(ValueError):
            vv.extract_vtk_slice(truncated_single, field_name="Vm", axis="z", index=0)

        truncated_multi = {
            "dimensions": (2, 2, 1),
            "fields": {"vec2": {"type": "float", "components": 2, "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}},
        }
        with self.assertRaises(ValueError):
            vv.extract_vtk_slice(truncated_multi, field_name="vec2", axis="z", index=0)

        invalid_comp = {
            "dimensions": (2, 2, 1),
            "fields": {"bad": {"type": "float", "components": 0, "values": [1.0, 2.0, 3.0, 4.0]}},
        }
        with self.assertRaises(ValueError):
            vv.extract_vtk_slice(invalid_comp, field_name="bad", axis="z", index=0)

    def test_summarize_vtk_snapshots_handles_present_and_absent_suites(self):
        absent = vv.summarize_vtk_snapshots(self.tmpdir)
        self.assertFalse(absent["present"])
        self.assertEqual(absent["suites"]["his"]["snapshot_count"], 0)
        self.assertEqual(absent["suites"]["cardiac"]["snapshot_count"], 0)

        his_dir = self.tmpdir / "vtk_snapshots" / "his"
        his_dir.mkdir(parents=True)
        (his_dir / "his_0000.vtk").write_text(
            "# vtk DataFile Version 3.0\n"
            "HARMONY HIS, iteration 0\n"
            "ASCII\n"
            "DATASET STRUCTURED_POINTS\n"
            "DIMENSIONS 2 1 1\n"
            "ORIGIN 0 0 0\n"
            "SPACING 0.1 0.1 0.1\n"
            "POINT_DATA 2\n"
            "SCALARS A_antigen float 1\n"
            "LOOKUP_TABLE default\n"
            "1.5 2.5\n",
            encoding="utf-8",
        )
        summary = vv.summarize_vtk_snapshots(self.tmpdir)
        self.assertTrue(summary["present"])
        self.assertEqual(summary["suites"]["his"]["snapshot_count"], 1)
        self.assertEqual(summary["suites"]["his"]["latest_file"], "his_0000.vtk")
        self.assertIn("A_antigen", summary["suites"]["his"]["fields"])
        self.assertEqual(summary["suites"]["cardiac"]["snapshot_count"], 0)

    def test_build_validation_visualization_report_graceful_on_missing_artifacts(self):
        report_none = vv.build_validation_visualization_report(None)
        self.assertFalse(report_none["present"])
        self.assertIn("ADR-0002", report_none["operational_boundary"])
        self.assertFalse(report_none["phase3_benchmarks"]["present"])
        self.assertFalse(report_none["telemetry"]["present"])
        self.assertFalse(report_none["hardware_profile"]["present"])
        self.assertFalse(report_none["vtk_snapshots"]["present"])

        (self.tmpdir / "colab_status.json").write_text(
            json.dumps({"status": "PASS", "phases": {}}),
            encoding="utf-8",
        )
        report_status_only = vv.build_validation_visualization_report(self.tmpdir)
        self.assertTrue(report_status_only["present"])
        self.assertEqual(report_status_only["colab_status"]["status"], "PASS")
        self.assertFalse(report_status_only["vtk_snapshots"]["present"])


class _ComparativeFixture:
    """Writes normalized comparative artifacts into a temp runs dir."""

    def __init__(self, tmpdir: Path):
        self.tmpdir = tmpdir
        self.runs_dir = tmpdir / "runs" / "colab_compare_run"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def write_manifest(self):
        manifest = {
            "schema_version": "1.0",
            "run_id": "run-viz-0001",
            "refs": {
                "candidate": {"ref": "HEAD", "commit_sha": "aaaa1111", "policies": ["dynamic_threshold", "adaptive"]},
                "baseline": {"ref": "bbbb2222", "commit_sha": "bbbb2222", "policies": ["dynamic_threshold"]},
                "official_baseline_policy": "dynamic_threshold",
                "sides": ["candidate", "baseline"],
            },
            "feedback_bias_note": "Mode A feedback bias note for visualization.",
            "boundary_note": "Pre-Cluster Validation boundary note.",
            "network_profiles_ref": "colab/cluster_profiles.json",
            "telemetry": {"artifact_path": str(self.runs_dir / "hardware_telemetry.log")},
            "session": {"verdict": "GO", "compatible_for_relative_compare": True},
        }
        path = self.runs_dir / "comparative_manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return path

    def write_samples_csv(self, rows):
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
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({c: row.get(c, "") for c in columns})
        return path


class TestColabComparativeVisualizationConsumption(unittest.TestCase):
    """Tests for consuming normalized comparative artifacts end-to-end with
    measured-vs-modeled labels and no automatic verdict."""

    def setUp(self):
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_colab_cmp_viz_"))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _base_samples(self):
        # candidate cardiac dynamic_threshold (np=2) median 2.4 ; adaptive median 1.2
        rows = []
        for i, w in enumerate([2.0, 2.2, 2.4, 2.6, 2.8]):
            rows.append({
                "sample_id": f"c_dt_np2_r{i}", "workload": "cardiac", "phase": "timed", "timed": True,
                "variant": "candidate", "git_ref": "aaaa1111", "policy": "dynamic_threshold", "algo": "default",
                "ranks": 2, "device": "all", "order_mode": "rotated", "repetition": i, "aba_slot": "",
                "seed": 42 + i, "run_index": i, "wall_time_s": w,
                "peak_step_time_s": w / 2.0, "migration_count": 3, "bytes_moved": 4096,
                "migration_time_s": 0.05, "verification_status": "PASS", "verification_detail": "ok", "exit_code": 0,
            })
        for i, w in enumerate([1.0, 1.1, 1.2, 1.3, 1.4]):
            rows.append({
                "sample_id": f"c_ad_np2_r{i}", "workload": "cardiac", "phase": "timed", "timed": True,
                "variant": "candidate", "git_ref": "aaaa1111", "policy": "adaptive", "algo": "default",
                "ranks": 2, "device": "all", "order_mode": "rotated", "repetition": i, "aba_slot": "",
                "seed": 42 + i, "run_index": 100 + i, "wall_time_s": w,
                "peak_step_time_s": w / 2.0, "migration_count": 1, "bytes_moved": 1024,
                "migration_time_s": 0.02, "verification_status": "PASS", "verification_detail": "ok", "exit_code": 0,
            })
        return rows

    def _base_projections(self):
        # projections for candidate cardiac adaptive np2 across profiles
        rows = []
        for profile, tp, delta, clamped in (
            ("loopback_reference", 1.2, "0.0", "false"),
            ("lan_10g", 1.5, "0.3", "false"),
            ("lan_10g", 1.6, "0.4", "false"),
            ("eth_congested", 3.0, "1.8", "false"),
        ):
            rows.append({
                "sample_id": "c_ad_np2_r0", "profile_name": profile, "variant": "candidate",
                "workload": "cardiac", "policy": "adaptive", "ranks": 2, "device": "all",
                "latency_us": "150.0", "bandwidth_GBps": "1.25", "asymmetry_ratio": "1.0",
                "comm_scope": "per_rank_critical_path", "B_used": "1048576", "M_used": "100",
                "bytes_unknown": "false", "messages_unknown": "false", "modeled_parametric": "false",
                "t_hockney_s": tp, "t_hockney_reference_s": "1.2", "t_comm_modeled_s": tp,
                "t_projected_s": tp, "t_projected_incremental_s": "", "projection_kind": "substitution_measured_local_comm",
                "t_delta_raw_s": delta, "clamped_to_zero": clamped,
                "wall_real_s": "1.0", "comm_measured_local_s": "",
                "B_halo_fixed": "524288", "M_halo_fixed": "50", "B_rebalance": "524288", "M_rebalance": "50",
                "b_m_assumption": "per-rank critical-path bytes/messages used as-is.",
                "notes": "", "feedback_bias_note": "Mode A feedback bias.", "value_domain": "modeled",
            })
        return rows

    def test_load_comparative_artifacts_reads_normalized_artifacts(self):
        import visualize_validation as vv
        fx = _ComparativeFixture(self.tmpdir)
        fx.write_manifest()
        fx.write_samples_csv(self._base_samples())
        fx.write_projections_csv(self._base_projections())

        art = vv.load_comparative_artifacts(str(fx.runs_dir))
        self.assertTrue(art["available"])
        self.assertEqual(str(fx.runs_dir), art["runs_dir"])
        self.assertEqual(10, art["sample_count"])
        self.assertEqual(4, art["projection_count"])
        self.assertIsInstance(art["manifest"], dict)
        self.assertEqual("dynamic_threshold", art["manifest"]["refs"]["official_baseline_policy"])
        self.assertEqual("Mode A feedback bias note for visualization.", art["feedback_bias_note"])
        self.assertIn("boundary_note", art)
        self.assertIsInstance(art["samples"], list)
        self.assertIsInstance(art["projections"], list)

    def test_summarize_measured_vs_modeled_labels_and_no_verdict(self):
        import visualize_validation as vv
        samples = self._base_samples()
        projections = self._base_projections()
        sm = vv.summarize_comparative_measured_vs_modeled(samples, projections)
        self.assertIn("measured_vs_modeled", sm)
        rows = sm["measured_vs_modeled"]
        self.assertTrue(len(rows) >= 1)
        # Every row must carry explicit measured_real / modeled value_domain labels.
        for row in rows:
            self.assertEqual("measured_real", row.get("measured_value_domain"))
            self.assertEqual("modeled", row.get("modeled_value_domain"))
            self.assertIn("workload", row)
            self.assertIn("policy", row)
            self.assertIn("ranks", row)
            self.assertIn("profile_name", row)
            self.assertIn("measured_wall_time_s", row)
            self.assertIn("modeled_t_projected_s", row)
        # Pairing works: candidate cardiac adaptive np2 vs lan_10g modeled median
        # of (1.5, 1.6) = 1.55; measured median of adaptive = 1.2.
        paired = {
            (r["workload"], r["policy"], r["ranks"], r["profile_name"]): r
            for r in rows
        }
        key = ("cardiac", "adaptive", 2, "lan_10g")
        self.assertIn(key, paired)
        self.assertAlmostEqual(paired[key]["measured_wall_time_s"], 1.2, places=6)
        self.assertAlmostEqual(paired[key]["modeled_t_projected_s"], 1.55, places=6)
        # No automatic verdict / winner field anywhere.
        payload = json.dumps(sm)
        self.assertNotIn("winner", payload.lower())
        self.assertNotIn("better", payload.lower())
        self.assertNotIn("worse", payload.lower())
        self.assertNotIn("verdict", payload.lower())
        self.assertIn("feedback_bias_note", sm)
        self.assertIn("boundary_note", sm)

    def test_build_comparative_visualization_report_no_verdict_and_notes(self):
        import visualize_validation as vv
        fx = _ComparativeFixture(self.tmpdir)
        fx.write_manifest()
        fx.write_samples_csv(self._base_samples())
        fx.write_projections_csv(self._base_projections())

        report = vv.build_comparative_visualization_report(str(fx.runs_dir))
        self.assertTrue(report["available"])
        self.assertTrue(report["comparative_artifacts"]["available"])
        self.assertIn("measured_vs_modeled", report)
        self.assertIn("feedback_bias_note", report)
        self.assertIn("boundary_note", report)
        self.assertEqual("Mode A feedback bias note for visualization.", report["feedback_bias_note"])
        payload = json.dumps(report)
        self.assertNotIn("winner", payload.lower())
        self.assertNotIn("better", payload.lower())
        self.assertNotIn("worse", payload.lower())

    def test_load_and_report_graceful_with_missing_artifacts(self):
        import visualize_validation as vv
        art = vv.load_comparative_artifacts(self.tmpdir / "does_not_exist")
        self.assertFalse(art["available"])
        self.assertEqual([], art["samples"])
        self.assertEqual([], art["projections"])

        report = vv.build_comparative_visualization_report(self.tmpdir / "does_not_exist")
        self.assertFalse(report["available"])
        self.assertIn("boundary_note", report)
        self.assertIn("feedback_bias_note", report)


if __name__ == "__main__":
    unittest.main()
