"""Hermetic tests for the discover-first comparative metrics extractor."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTOR = REPO_ROOT / "colab" / "metrics_extract.py"
SCHEMA_DOC = REPO_ROOT / "colab" / "METRICS_SCHEMA.md"
COLAB_DIR = REPO_ROOT / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

ALL_WORKLOADS = (
    "his", "ocean", "lu", "map", "cardiac", "kneighbor", "leanmd",
)
EXAMPLE_WORKLOADS = ("his", "ocean", "lu", "map", "cardiac")
BENCHMARK_WORKLOADS = ("kneighbor", "leanmd")
EXPECTED_METRICS = (
    "wall_time_s",
    "loop_time_s",
    "peak_step_time_s",
    "migration_count",
    "bytes_moved",
    "migration_time_s",
    "verification_status",
    "verification_detail",
)
EXPECTED_SAMPLE_COLUMNS = (
    "sample_id",
    "workload",
    "phase",
    "timed",
    "variant",
    "git_ref",
    "policy",
    "algo",
    "ranks",
    "device",
    "order_mode",
    "repetition",
    "aba_slot",
    "seed",
    "run_index",
    "wall_time_s",
    "loop_time_s",
    "peak_step_time_s",
    "migration_count",
    "bytes_moved",
    "migration_time_s",
    "verification_status",
    "verification_detail",
    "exit_code",
)

EXAMPLE_VALUES = {
    "his": (1.25, 4096, 2, 0.02, 0.18),
    "ocean": (1.75, 6144, 3, 0.03, 0.20),
    "lu": (2.25, 8192, 4, 0.04, 0.22),
    "map": (2.75, 10240, 5, 0.05, 0.24),
    "cardiac": (3.25, 12288, 6, 0.06, 0.26),
}
BENCHMARK_VALUES = {
    "kneighbor": (2.00, 1.60, 2, 8192, 0.02, 0.22),
    "leanmd": (2.50, 2.10, 3, 12288, 0.03, 0.28),
}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _meta(sample_id: str, workload: str, exit_code: int = 0) -> dict:
    return {
        "sample_id": sample_id,
        "workload": workload,
        "exit_code": exit_code,
        "timed": True,
        "phase": "timed",
    }


def _write_example_sample(root: Path, workload: str, sample_id: str) -> None:
    wall_s, bytes_moved, applied, migration_s, peak = EXAMPLE_VALUES[workload]
    sample_dir = root / workload / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    _write_json(sample_dir / "meta.json", _meta(sample_id, workload))
    _write_json(sample_dir / "execution_report.json", {
        "format": "harmony-execution-report",
        "version": 2,
        "application": {
            "name": workload,
            "results": {"Verification": "passed (fixture)"},
        },
        "run": {
            "wall_s": wall_s,
            "iterations": 10,
            "mpi_processes": 2,
            "devices": 2,
            "balancing_applied": applied,
            "bytes_migrated": bytes_moved,
            "migration_s": migration_s,
        },
        "intervals": [
            {"first_iteration": 1, "last_iteration": 5, "wall_s": wall_s * 0.5},
            {"first_iteration": 6, "last_iteration": 10, "wall_s": wall_s * 0.5},
        ],
        "balancing": [
            {
                "applied": True,
                "iteration_s_before": peak,
                "iteration_s_after": peak * 0.6,
                "bytes_moved": bytes_moved // applied,
                "migration_s": migration_s / applied,
            }
        ],
    })
    (sample_dir / "report.csv").write_text(
        "#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,"
        "balance_attempts,balance_attempts_applied,bytes_moved\n"
        f"run,{wall_s},10,2,2,0,0,2,{applied},{bytes_moved}\n"
        "#timeline,rank,device,wall_s,opencl_kernels_s,opencl_copies_s,wait_opencl_s,"
        "wait_mpi_halo_s,wait_mpi_other_s,wait_host_s\n"
        f"timeline,0,0,{wall_s},0.8,0.1,0.1,0.1,0.05,0.1\n"
        "#balance,number,iteration,policy,applied,iteration_s_before,iteration_s_after,"
        "bytes_moved,migration_s,decision_s,warmup_probe,reason,algorithm\n"
        f"balance,1,5,dynamic threshold,1,{peak},{peak * 0.6},"
        f"{bytes_moved // applied},{migration_s / applied},0.001,0,fixture,erad\n",
        encoding="utf-8",
    )
    (sample_dir / "run.log").write_text("fixture example completed\n", encoding="utf-8")


def _write_benchmark_sample(root: Path, workload: str, sample_id: str) -> None:
    wall_s, loop_s, applied, bytes_moved, migration_s, peak = BENCHMARK_VALUES[workload]
    sample_dir = root / workload / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    _write_json(sample_dir / "meta.json", _meta(sample_id, workload))
    (sample_dir / "steps.csv").write_text(
        "iteration,step_time_s,action,rebalanced,rebalance_gain,execution_mode\n"
        f"0,{peak * 0.5:.9f},compute,0,0.0,gpu_opencl\n"
        f"1,{peak:.9f},rebalance,1,0.01,gpu_opencl\n"
        f"2,{peak * 0.6:.9f},compute,0,0.0,gpu_opencl\n",
        encoding="utf-8",
    )
    (sample_dir / "report.csv").write_text(
        "#run,wall_s,iterations,mpi_processes,devices,warmup_probes,warmup_probes_applied,"
        "balance_attempts,balance_attempts_applied,bytes_moved\n"
        f"run,{wall_s},3,2,2,0,0,{applied},{applied},{bytes_moved}\n"
        "#balance,number,iteration,policy,applied,iteration_s_before,iteration_s_after,"
        "bytes_moved,migration_s,decision_s,warmup_probe,reason,algorithm\n"
        f"balance,1,2,dynamic threshold,1,0.20,0.19,8000,0.01,0.001,0,fixture,erad\n"
        f"balance,2,3,dynamic threshold,1,0.19,0.18,{bytes_moved - 8000},{migration_s - 0.01},"
        "0.001,0,fixture,erad\n",
        encoding="utf-8",
    )
    (sample_dir / "run.log").write_text(
        f"[{workload}] algo=erad mode=gpu_opencl total_time_s={wall_s:.6f} "
        f"loop_time_s={loop_s:.6f} num_rebalances={applied} avg_rebalance_gain=0.010000\n",
        encoding="utf-8",
    )


def _write_fixture_root(root: Path) -> None:
    for index, workload in enumerate(EXAMPLE_WORKLOADS):
        _write_example_sample(root, workload, f"{workload}_s{index}")
    for index, workload in enumerate(BENCHMARK_WORKLOADS):
        _write_benchmark_sample(root, workload, f"{workload}_s{index}")


def _fixture_sample_id(workload: str) -> str:
    if workload in EXAMPLE_WORKLOADS:
        return f"{workload}_s{EXAMPLE_WORKLOADS.index(workload)}"
    return f"{workload}_s{BENCHMARK_WORKLOADS.index(workload)}"


def _write_fixture_manifest(root: Path) -> Path:
    samples = []
    for index, workload in enumerate(ALL_WORKLOADS):
        sample_id = _fixture_sample_id(workload)
        sample_dir = root / workload / sample_id
        artifacts = {
            "log": str(sample_dir / "run.log"),
            "meta_json": str(sample_dir / "meta.json"),
            "report_csv": str(sample_dir / "report.csv"),
        }
        if workload in EXAMPLE_WORKLOADS:
            artifacts["execution_report"] = str(sample_dir / "execution_report.json")
        else:
            artifacts["output_csv"] = str(sample_dir / "steps.csv")
        samples.append({
            "run_index": index,
            "sample_id": sample_id,
            "phase": "timed",
            "timed": True,
            "workload": workload,
            "variant": "candidate",
            "git_ref": "HEAD",
            "policy": "adaptive",
            "algo": "erad",
            "ranks": 2,
            "device": "all",
            "order_mode": "rotated",
            "repetition": index % 3,
            "aba_slot": "",
            "seed": 42 + index,
            "artifacts": artifacts,
        })
    manifest_path = root / "comparative_manifest.json"
    _write_json(manifest_path, {"schema_version": "1.0", "samples": samples})
    return manifest_path


def _run_extractor(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(EXTRACTOR), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


class TestMetricsDiscovery(unittest.TestCase):
    """Discovery classification through the public CLI."""

    def test_discover_classifies_every_metric_for_all_seven_workloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            _write_fixture_root(root)
            discovery_path = Path(tmp) / "metrics_discovery.json"

            result = _run_extractor(
                "discover",
                "--inputs-root", root,
                "--output", discovery_path,
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
            self.assertTrue(discovery_path.is_file())

            discovery = json.loads(discovery_path.read_text(encoding="utf-8"))
            self.assertEqual(discovery["schema_version"], "1.0")
            self.assertEqual(discovery["workloads"], list(ALL_WORKLOADS))
            self.assertEqual(discovery["metrics"], list(EXPECTED_METRICS))

            for workload in ALL_WORKLOADS:
                workload_entry = discovery["per_workload"][workload]
                statuses = {
                    name: workload_entry["metrics"][name]["status"]
                    for name in EXPECTED_METRICS
                }
                self.assertTrue(
                    set(statuses.values()) <= {"available", "derivable", "unavailable"},
                    f"unexpected status for {workload}: {statuses}",
                )
                self.assertEqual(statuses["wall_time_s"], "available")
                self.assertEqual(statuses["migration_count"], "available")
                self.assertEqual(statuses["bytes_moved"], "available")
                self.assertEqual(statuses["verification_status"], "derivable")
                self.assertEqual(statuses["peak_step_time_s"], "derivable")
                if workload in BENCHMARK_WORKLOADS:
                    self.assertEqual(statuses["loop_time_s"], "available")
                    self.assertEqual(statuses["migration_time_s"], "derivable")
                else:
                    self.assertEqual(statuses["loop_time_s"], "unavailable")
                    self.assertEqual(statuses["migration_time_s"], "available")

            his_sources = discovery["per_workload"]["his"]["metrics"]["wall_time_s"]["sources"]
            kn_sources = discovery["per_workload"]["kneighbor"]["metrics"]["peak_step_time_s"]["sources"]
            self.assertTrue(any("execution_report.run.wall_s" in source for source in his_sources))
            self.assertTrue(any("step_time_s" in source for source in kn_sources))

            for metric in EXPECTED_METRICS:
                statuses = [
                    discovery["per_workload"][workload]["metrics"][metric]["status"]
                    for workload in ALL_WORKLOADS
                ]
                self.assertTrue(
                    any(status != "unavailable" for status in statuses),
                    f"no real source observed for {metric}",
                )

            serialized = json.dumps(discovery).lower()
            for modeled_name in ("t_hockney", "b_used", "m_used", "bandwidth", "latency_us"):
                self.assertNotIn(modeled_name, serialized)

    def test_discover_infers_workloads_from_runner_sample_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs" / "samples"
            for workload in ALL_WORKLOADS:
                sample_dir = root / f"{workload}_np2_adaptive"
                sample_dir.mkdir(parents=True, exist_ok=True)
                _write_json(sample_dir / "meta.json", {"sample_id": f"{workload}_sample"})

            discovery_path = Path(tmp) / "discovery.json"
            result = _run_extractor(
                "discover",
                "--inputs-root", root.parent.parent,
                "--output", discovery_path,
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
            discovery = json.loads(discovery_path.read_text(encoding="utf-8"))
            for workload in ALL_WORKLOADS:
                self.assertEqual(discovery["per_workload"][workload]["sample_count"], 1, workload)

    def test_inspect_is_an_alias_for_discover(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            _write_fixture_root(root)
            discovery_path = Path(tmp) / "inspection.json"

            result = _run_extractor(
                "inspect",
                "--inputs-root", root,
                "--output", discovery_path,
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
            discovery = json.loads(discovery_path.read_text(encoding="utf-8"))
            self.assertEqual(discovery["workloads"], list(ALL_WORKLOADS))


class TestMetricsNormalization(unittest.TestCase):
    """Normalization through the public CLI."""

    def test_normalize_maps_known_fixtures_to_one_row_per_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            _write_fixture_root(root)
            manifest_path = _write_fixture_manifest(root)
            csv_path = Path(tmp) / "comparative_samples.csv"
            metrics_manifest_path = Path(tmp) / "metrics_manifest.json"

            result = _run_extractor(
                "normalize",
                "--inputs-root", root,
                "--manifest", manifest_path,
                "--csv", csv_path,
                "--manifest-out", metrics_manifest_path,
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
            self.assertTrue(csv_path.is_file())

            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 7)
            sample_ids = [row["sample_id"] for row in rows]
            self.assertEqual(len(sample_ids), len(set(sample_ids)))
            by_id = {row["sample_id"]: row for row in rows}

            his = by_id[_fixture_sample_id("his")]
            self.assertEqual(his["workload"], "his")
            self.assertEqual(his["variant"], "candidate")
            self.assertEqual(his["git_ref"], "HEAD")
            self.assertEqual(his["aba_slot"], "")
            self.assertAlmostEqual(float(his["wall_time_s"]), 1.25, places=6)
            self.assertEqual(his["loop_time_s"], "NA")
            self.assertAlmostEqual(float(his["peak_step_time_s"]), 0.18, places=6)
            self.assertEqual(int(his["migration_count"]), 2)
            self.assertEqual(int(his["bytes_moved"]), 4096)
            self.assertAlmostEqual(float(his["migration_time_s"]), 0.02, places=6)
            self.assertEqual(his["verification_status"], "PASS")
            self.assertIn("Verification=passed (fixture)", his["verification_detail"])

            kn = by_id[_fixture_sample_id("kneighbor")]
            self.assertAlmostEqual(float(kn["wall_time_s"]), 2.0, places=6)
            self.assertAlmostEqual(float(kn["loop_time_s"]), 1.6, places=6)
            self.assertAlmostEqual(float(kn["peak_step_time_s"]), 0.22, places=6)
            self.assertEqual(int(kn["migration_count"]), 2)
            self.assertEqual(int(kn["bytes_moved"]), 8192)
            self.assertAlmostEqual(float(kn["migration_time_s"]), 0.02, places=6)
            self.assertEqual(kn["verification_status"], "PASS")
            self.assertIn("exit_code=0", kn["verification_detail"])


    def test_normalize_marks_unavailable_fields_na_and_records_missing_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            _write_fixture_root(root)
            manifest_path = _write_fixture_manifest(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            failed_id = "kneighbor_failed"
            failed_meta = root / "kneighbor" / "failed_meta.json"
            _write_json(failed_meta, _meta(failed_id, "kneighbor", exit_code=1))
            failed_sample = next(
                sample for sample in manifest["samples"] if sample["workload"] == "kneighbor"
            )
            failed_sample["sample_id"] = failed_id
            failed_sample["artifacts"] = {"meta_json": str(failed_meta)}

            his_sample = next(sample for sample in manifest["samples"] if sample["workload"] == "his")
            warmup = dict(his_sample)
            warmup.update({"sample_id": "warmup_his", "phase": "warmup", "timed": False, "run_index": 99})
            manifest["samples"].append(warmup)
            _write_json(manifest_path, manifest)

            csv_path = Path(tmp) / "comparative_samples.csv"
            metrics_manifest_path = Path(tmp) / "metrics_manifest.json"
            result = _run_extractor(
                "normalize",
                "--inputs-root", root,
                "--manifest", manifest_path,
                "--csv", csv_path,
                "--manifest-out", metrics_manifest_path,
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)

            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 7)
            self.assertNotIn("warmup_his", {row["sample_id"] for row in rows})
            failed_row = next(row for row in rows if row["sample_id"] == failed_id)
            for metric in (
                "wall_time_s",
                "loop_time_s",
                "peak_step_time_s",
                "migration_count",
                "bytes_moved",
                "migration_time_s",
            ):
                self.assertEqual(failed_row[metric], "NA", metric)
            self.assertEqual(failed_row["verification_status"], "FAIL")
            self.assertEqual(failed_row["exit_code"], "1")

            metrics_manifest = json.loads(metrics_manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(metrics_manifest["missing_metrics"]["by_sample"][failed_id]),
                {
                    "wall_time_s",
                    "loop_time_s",
                    "peak_step_time_s",
                    "migration_count",
                    "bytes_moved",
                    "migration_time_s",
                },
            )
            self.assertIn(
                "wall_time_s",
                metrics_manifest["missing_metrics"]["by_workload"]["kneighbor"],
            )

    def test_normalize_rejects_duplicate_sample_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            _write_fixture_root(root)
            manifest_path = _write_fixture_manifest(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["samples"][1]["sample_id"] = manifest["samples"][0]["sample_id"]
            _write_json(manifest_path, manifest)

            result = _run_extractor(
                "normalize",
                "--inputs-root", root,
                "--manifest", manifest_path,
                "--csv", Path(tmp) / "comparative_samples.csv",
                "--manifest-out", Path(tmp) / "metrics_manifest.json",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Duplicate sample_id", result.stderr)


class TestMetricsVerification(unittest.TestCase):
    """Direct checks for verification status classification rules."""

    def test_checksum_only_is_unverified(self):
        import metrics_extract as me

        exec_report = {
            "application": {"results": {"Checksum": "4960414f60b28783"}}
        }
        status, detail = me._verification(exec_report, "", 0)
        self.assertEqual(status, "UNVERIFIED")
        self.assertIn("Checksum=4960414f60b28783", detail)
        self.assertIn("exit_code=0", detail)

    def test_checksum_in_log_only_is_unverified(self):
        import metrics_extract as me

        status, detail = me._verification({}, "Run finished. Checksum=707278a6b26de0e3\n", 0)
        self.assertEqual(status, "UNVERIFIED")
        self.assertIn("Checksum=707278a6b26de0e3", detail)
        self.assertIn("exit_code=0", detail)

    def test_results_without_verification_key_is_unverified(self):
        import metrics_extract as me

        exec_report = {
            "application": {
                "results": {
                    "Activated cells": "100.0 %",
                    "Conduction velocity": "0.51 m/s",
                }
            }
        }
        status, detail = me._verification(exec_report, "", 0)
        self.assertEqual(status, "UNVERIFIED")
        self.assertIn("Conduction velocity=0.51 m/s", detail)
        self.assertIn("exit_code=0", detail)

    def test_explicit_pass_is_pass(self):
        import metrics_extract as me

        exec_report = {
            "application": {"results": {"Verification": "passed (fixture)"}}
        }
        status, detail = me._verification(exec_report, "", 0)
        self.assertEqual(status, "PASS")
        self.assertIn("Verification=passed (fixture)", detail)

    def test_checksum_with_explicit_pass_is_pass(self):
        import metrics_extract as me

        exec_report = {
            "application": {
                "results": {
                    "Checksum": "4960414f60b28783",
                    "Verification": "passed (CPU sequential)",
                }
            }
        }
        status, detail = me._verification(exec_report, "", 0)
        self.assertEqual(status, "PASS")
        self.assertIn("Verification=passed (CPU sequential)", detail)
        self.assertIn("Checksum=4960414f60b28783", detail)

    def test_failed_verification_is_fail(self):
        import metrics_extract as me

        exec_report = {
            "application": {"results": {"Verification": "failed: mismatch at index 4"}}
        }
        status, detail = me._verification(exec_report, "", 0)
        self.assertEqual(status, "FAIL")

    def test_exit_code_nonzero_is_fail(self):
        import metrics_extract as me

        exec_report = {
            "application": {"results": {"Checksum": "4960414f60b28783"}}
        }
        status, detail = me._verification(exec_report, "", 1)
        self.assertEqual(status, "FAIL")


class TestMetricsSchema(unittest.TestCase):
    """Frozen schema documentation stays aligned with the emitted artifact."""

    def test_documented_schema_matches_emitted_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            _write_fixture_root(root)
            manifest_path = _write_fixture_manifest(root)
            csv_path = Path(tmp) / "comparative_samples.csv"

            result = _run_extractor(
                "normalize",
                "--inputs-root", root,
                "--manifest", manifest_path,
                "--csv", csv_path,
                "--manifest-out", Path(tmp) / "metrics_manifest.json",
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
            with csv_path.open(encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader)
            self.assertEqual(tuple(header), EXPECTED_SAMPLE_COLUMNS)

        self.assertTrue(SCHEMA_DOC.is_file(), "missing colab/METRICS_SCHEMA.md")
        doc_text = SCHEMA_DOC.read_text(encoding="utf-8")
        documented = [
            line.split("`", 2)[1]
            for line in doc_text.splitlines()
            if line.startswith("| `") and "`" in line[3:]
        ]
        self.assertEqual(documented, list(EXPECTED_SAMPLE_COLUMNS))
        lowered = doc_text.lower()
        for modeled_name in ("t_hockney", "b_used", "m_used", "bandwidth", "latency_us"):
            self.assertNotIn(modeled_name, lowered)


if __name__ == "__main__":
    unittest.main()
