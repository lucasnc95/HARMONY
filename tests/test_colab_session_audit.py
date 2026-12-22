"""Hermetic tests for colab/session_audit.py (issue #36).

Covers verdict logic, heuristic naming/presence, profile diff/compatibility,
override recording, and stats-limited behavior. No real GPU required.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "colab"
AUDIT_PY = COLAB_DIR / "session_audit.py"
AUDIT_SH = COLAB_DIR / "session_audit.sh"

sys.path.insert(0, str(COLAB_DIR))
import session_audit as sa  # noqa: E402


def _write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _base_inventory(*, gpu_count: int = 1, has_opencl: bool = True, has_mpi: bool = True) -> dict:
    return {
        "gpu": {
            "count": gpu_count,
            "devices": [
                {
                    "name": "Tesla T4",
                    "driver_version": "535.104.05",
                    "memory_mib": 15360,
                    "cuda_version": "12.2",
                    "compute_cap": "7.5",
                }
            ]
            if gpu_count > 0
            else [],
        },
        "cpu": {
            "model": "Intel(R) Xeon(R) CPU",
            "logical_cores": 4,
            "physical_cores": 2,
            "affinity": "0-3",
            "governor": "unknown",
        },
        "memory": {"mem_total_kib": 16 * 1024 * 1024, "mem_available_kib": 12 * 1024 * 1024},
        "cgroup": {"cpu_max": "max 100000", "memory_max": "max"},
        "virtualization": {"hypervisor": "kvm", "systemd_detect_virt": "kvm"},
        "mpi": {"available": has_mpi, "version": "Open MPI 4.1.5" if has_mpi else None},
        "opencl": {
            "available": has_opencl,
            "platforms": [
                {
                    "name": "NVIDIA CUDA",
                    "version": "OpenCL 3.0 CUDA 12.2.128",
                    "devices": [{"name": "Tesla T4", "type": "GPU"}],
                }
            ]
            if has_opencl
            else [],
        },
        "mps": {"detected": False, "enabled": False, "note": "detected/recorded only; never enabled/required"},
        "storage": {"path": "/tmp", "fstype": "tmpfs", "mount_source": "tmpfs"},
        "tooling": {"python": sys.version.split()[0], "clinfo": has_opencl, "nvidia_smi": gpu_count > 0},
    }


def _bench_samples(n: int, base: float = 100.0, spread: float = 1.0) -> list[float]:
    # deterministic small spread
    if n <= 0:
        return []
    if n == 1:
        return [base]
    step = spread / max(1, n - 1)
    return [base + i * step for i in range(n)]


def _microbench_result(n: int = 5, noisy: bool = False, throttled: bool = False) -> dict:
    spread = 50.0 if noisy else 1.0
    base = 100.0
    # throttling: second half much slower (drift)
    h2d = _bench_samples(n, base=base, spread=spread)
    d2h = _bench_samples(n, base=base + 1.0, spread=spread)
    if throttled and n >= 4:
        for i in range(n // 2, n):
            h2d[i] = h2d[i] * 1.8
            d2h[i] = d2h[i] * 1.8
    return {
        "h2d_common_bytes_per_s": {"size_bytes": 1048576, "samples": h2d},
        "d2h_common_bytes_per_s": {"size_bytes": 1048576, "samples": d2h},
        "h2d_pinned_bytes_per_s": {"size_bytes": 1048576, "samples": _bench_samples(n, base=120.0, spread=spread / 2)},
        "d2h_pinned_bytes_per_s": {"size_bytes": 1048576, "samples": _bench_samples(n, base=121.0, spread=spread / 2)},
        "kernel_launch_us": {"samples": _bench_samples(n, base=20.0, spread=0.5)},
        "kernel_sync_us": {"samples": _bench_samples(n, base=40.0, spread=0.5)},
        "host_memcpy_bytes_per_s": {"size_bytes": 1048576, "samples": _bench_samples(n, base=5000.0, spread=10.0)},
        "local_fs_write_bytes_per_s": {"size_bytes": 1048576, "samples": _bench_samples(n, base=800.0, spread=5.0)},
        "local_fs_read_bytes_per_s": {"size_bytes": 1048576, "samples": _bench_samples(n, base=900.0, spread=5.0)},
        "meta": {"warmup": 1, "repetitions": n, "opencl_stack": "nvidia", "notes": []},
    }


class TestStats(unittest.TestCase):
    def test_stats_limited_when_n_lt_5(self):
        stats = sa.compute_dispersion([10.0, 11.0, 12.0])
        self.assertEqual(stats["n"], 3)
        self.assertTrue(stats["stats_limited"])
        self.assertEqual(stats["median"], 11.0)
        self.assertEqual(stats["min"], 10.0)
        self.assertEqual(stats["max"], 12.0)
        self.assertIsNone(stats["iqr"])
        self.assertIsNone(stats["p05"])
        self.assertIsNone(stats["p95"])
        self.assertIsNone(stats["mad"])
        self.assertIsNone(stats["cv"])

    def test_stats_full_when_n_ge_5(self):
        stats = sa.compute_dispersion([10.0, 11.0, 12.0, 13.0, 14.0])
        self.assertEqual(stats["n"], 5)
        self.assertFalse(stats["stats_limited"])
        self.assertIsNotNone(stats["iqr"])
        self.assertIsNotNone(stats["p05"])
        self.assertIsNotNone(stats["p95"])
        self.assertEqual(stats["min"], 10.0)
        self.assertEqual(stats["max"], 14.0)

    def test_stats_empty(self):
        stats = sa.compute_dispersion([])
        self.assertEqual(stats["n"], 0)
        self.assertTrue(stats["stats_limited"])
        self.assertIsNone(stats["median"])


class TestVerdictAndHeuristics(unittest.TestCase):
    def test_go_when_healthy(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=5, noisy=False)
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "GO")
        self.assertTrue(any(k.startswith("HEURISTIC_") for k in heur))
        # required named heuristics present
        for name in (
            "HEURISTIC_H2D_COMMON_MEDIAN_BYTES_PER_S",
            "HEURISTIC_D2H_COMMON_MEDIAN_BYTES_PER_S",
            "HEURISTIC_H2D_PINNED_MEDIAN_BYTES_PER_S",
            "HEURISTIC_KERNEL_LAUNCH_MEDIAN_US",
            "HEURISTIC_WARN_CV",
            "HEURISTIC_WARN_DRIFT_RATIO",
            "HEURISTIC_OBSERVED_MAX_CV",
            "HEURISTIC_OBSERVED_MAX_DRIFT_RATIO",
        ):
            self.assertIn(name, heur)
        self.assertEqual(reasons, [])

    def test_nogo_on_missing_gpu_hard_failure(self):
        inventory = _base_inventory(gpu_count=0)
        micro = _microbench_result(n=5)
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "NO-GO")
        self.assertTrue(any("gpu" in r.lower() or "no gpu" in r.lower() for r in reasons))

    def test_nogo_on_opencl_unavailable(self):
        inventory = _base_inventory(has_opencl=False)
        micro = _microbench_result(n=5)
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "NO-GO")
        self.assertTrue(any("opencl" in r.lower() for r in reasons))

    def test_nogo_on_mpi_unavailable(self):
        inventory = _base_inventory(has_mpi=False)
        micro = _microbench_result(n=5)
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "NO-GO")
        self.assertTrue(any("mpi" in r.lower() for r in reasons))

    def test_warn_on_quality_noise(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=7, noisy=True)
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "WARN")
        self.assertTrue(any("noise" in r.lower() or "cv" in r.lower() for r in reasons))

    def test_warn_on_drift_throttling(self):
        inventory = _base_inventory()
        # Upward drift (second half slower / higher time)
        micro = _microbench_result(n=8, noisy=False, throttled=True)
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "WARN")
        self.assertTrue(any("drift" in r.lower() or "throttl" in r.lower() for r in reasons))

    def test_warn_on_downward_drift(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=8, noisy=False)
        # Downward drift (second half drops significantly, e.g. throughput drops by 50%)
        h2d_samples = micro["h2d_common_bytes_per_s"]["samples"]
        for i in range(len(h2d_samples) // 2, len(h2d_samples)):
            h2d_samples[i] = h2d_samples[i] * 0.5
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "WARN")
        self.assertTrue(any("drift" in r.lower() for r in reasons))

    def test_warn_on_upper_tail_spike(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=10, noisy=False)
        # Upper tail outlier: p95/median > 1.50
        micro["h2d_common_bytes_per_s"]["samples"][-1] = 1000.0
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "WARN")
        self.assertTrue(any("p95/median" in r.lower() for r in reasons))

    def test_warn_on_lower_tail_drop(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=10, noisy=False)
        # Lower tail outlier: severe drop so median/p05 > 1.50
        micro["h2d_common_bytes_per_s"]["samples"][0] = 10.0
        heur, verdict, reasons = sa.evaluate_profile(inventory, micro)
        self.assertEqual(verdict, "WARN")
        self.assertTrue(any("median/p05" in r.lower() for r in reasons))

    def test_strict_mode_demotes_drift_and_tail_warn_to_nogo(self):
        inventory = _base_inventory()
        # Downward drift with strict=True
        micro_drift = _microbench_result(n=8, noisy=False)
        for i in range(len(micro_drift["h2d_common_bytes_per_s"]["samples"]) // 2, len(micro_drift["h2d_common_bytes_per_s"]["samples"])):
            micro_drift["h2d_common_bytes_per_s"]["samples"][i] *= 0.5
        profile_drift = sa.build_profile(inventory=inventory, microbenchmarks=micro_drift, strict=True)
        self.assertEqual(profile_drift["verdict"]["raw_verdict"], "WARN")
        self.assertEqual(profile_drift["verdict"]["effective_verdict"], "NO-GO")

        # Lower tail drop with strict=True
        micro_tail = _microbench_result(n=10, noisy=False)
        micro_tail["h2d_common_bytes_per_s"]["samples"][0] = 10.0
        profile_tail = sa.build_profile(inventory=inventory, microbenchmarks=micro_tail, strict=True)
        self.assertEqual(profile_tail["verdict"]["raw_verdict"], "WARN")
        self.assertEqual(profile_tail["verdict"]["effective_verdict"], "NO-GO")

    def test_heuristic_names_are_prefixed(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=5)
        heur, _, _ = sa.evaluate_profile(inventory, micro)
        for k in heur:
            self.assertTrue(k.startswith("HEURISTIC_"), k)


class TestOverrideAndDiff(unittest.TestCase):
    def test_allow_warn_records_override(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=7, noisy=True)
        profile = sa.build_profile(
            inventory=inventory,
            microbenchmarks=micro,
            allow_warn=True,
            strict=False,
            previous_profile=None,
        )
        self.assertEqual(profile["verdict"]["raw_verdict"], "WARN")
        self.assertEqual(profile["verdict"]["effective_verdict"], "GO")
        self.assertTrue(profile["verdict"]["override"]["allow_warn"])
        self.assertFalse(profile["verdict"]["override"]["strict"])
        self.assertTrue(profile["verdict"]["override"]["applied"])

    def test_strict_records_override_on_warn(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=7, noisy=True)
        profile = sa.build_profile(
            inventory=inventory,
            microbenchmarks=micro,
            allow_warn=False,
            strict=True,
            previous_profile=None,
        )
        self.assertEqual(profile["verdict"]["raw_verdict"], "WARN")
        self.assertEqual(profile["verdict"]["effective_verdict"], "NO-GO")
        self.assertTrue(profile["verdict"]["override"]["strict"])
        self.assertTrue(profile["verdict"]["override"]["applied"])

    def test_strict_does_not_upgrade_go(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=5, noisy=False)
        profile = sa.build_profile(
            inventory=inventory,
            microbenchmarks=micro,
            allow_warn=False,
            strict=True,
            previous_profile=None,
        )
        self.assertEqual(profile["verdict"]["raw_verdict"], "GO")
        self.assertEqual(profile["verdict"]["effective_verdict"], "GO")
        self.assertFalse(profile["verdict"]["override"]["applied"])

    def test_diff_compatible_when_same_gpu_and_stack(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=5)
        prev = sa.build_profile(inventory=inventory, microbenchmarks=micro)
        curr = sa.build_profile(inventory=inventory, microbenchmarks=micro, previous_profile=prev)
        diff = curr["diff_against_previous"]
        self.assertIsNotNone(diff)
        self.assertTrue(diff["compatible_for_relative_compare"])
        self.assertIn("notes", diff)

    def test_diff_incompatible_when_gpu_changes(self):
        inv1 = _base_inventory()
        micro = _microbench_result(n=5)
        prev = sa.build_profile(inventory=inv1, microbenchmarks=micro)
        inv2 = _base_inventory()
        inv2["gpu"]["devices"][0]["name"] = "NVIDIA A100"
        curr = sa.build_profile(inventory=inv2, microbenchmarks=micro, previous_profile=prev)
        diff = curr["diff_against_previous"]
        self.assertFalse(diff["compatible_for_relative_compare"])
        notes = " ".join(diff.get("notes", [])).lower()
        self.assertTrue("gpu" in notes or "device" in notes)

    def test_diff_incompatible_when_opencl_stack_changes(self):
        inv1 = _base_inventory()
        micro = _microbench_result(n=5)
        prev = sa.build_profile(inventory=inv1, microbenchmarks=micro)
        inv2 = _base_inventory()
        inv2["opencl"]["platforms"][0]["name"] = "Intel(R) OpenCL"
        curr = sa.build_profile(inventory=inv2, microbenchmarks=micro, previous_profile=inv2 and prev)
        # rebuild prev to ensure consistent: use inv1 prev, curr with inv2
        curr = sa.build_profile(inventory=inv2, microbenchmarks=micro, previous_profile=prev)
        diff = curr["diff_against_previous"]
        self.assertFalse(diff["compatible_for_relative_compare"])


class TestMicrobenchSchema(unittest.TestCase):
    def test_profile_schema_contains_required_fields(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=5)
        profile = sa.build_profile(inventory=inventory, microbenchmarks=micro)
        for key in ("schema_version", "inventory", "microbenchmarks", "heuristics", "verdict", "diff_against_previous"):
            self.assertIn(key, profile)
        self.assertIn("raw_verdict", profile["verdict"])
        self.assertIn("effective_verdict", profile["verdict"])
        self.assertIn("override", profile["verdict"])
        # microbench stats present
        mb = profile["microbenchmarks"]
        self.assertIn("h2d_common_bytes_per_s", mb)
        self.assertIn("stats", mb["h2d_common_bytes_per_s"])
        self.assertIn("samples", mb["h2d_common_bytes_per_s"])
        # mps recorded only
        self.assertIn("mps", profile["inventory"])
        self.assertFalse(profile["inventory"]["mps"]["enabled"])

    def test_stats_limited_recorded_in_microbenchmarks(self):
        inventory = _base_inventory()
        micro = _microbench_result(n=3)
        profile = sa.build_profile(inventory=inventory, microbenchmarks=micro)
        h2d_stats = profile["microbenchmarks"]["h2d_common_bytes_per_s"]["stats"]
        self.assertTrue(h2d_stats["stats_limited"])
        self.assertIsNone(h2d_stats["iqr"])
        self.assertIsNone(h2d_stats["p05"])
        self.assertIsNone(h2d_stats["p95"])
        # profile-level flag
        self.assertTrue(profile.get("stats_limited_any"))


class TestCLIHermetic(unittest.TestCase):
    def test_cli_with_mocked_probes_writes_profile(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            inv = _base_inventory()
            micro = _microbench_result(n=5)
            inv_path = td_path / "inventory.json"
            micro_path = td_path / "micro.json"
            out_path = td_path / "session_profile.json"
            inv_path.write_text(json.dumps(inv), encoding="utf-8")
            micro_path.write_text(json.dumps(micro), encoding="utf-8")

            cmd = [
                sys.executable,
                str(AUDIT_PY),
                "--inventory-json", str(inv_path),
                "--microbench-json", str(micro_path),
                "--output", str(out_path),
            ]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            self.assertTrue(out_path.exists())
            profile = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(profile["verdict"]["effective_verdict"], "GO")
            self.assertIn("HEURISTIC_H2D_COMMON_MEDIAN_BYTES_PER_S", profile["heuristics"])

    def test_cli_records_allow_warn_override(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            inv = _base_inventory()
            micro = _microbench_result(n=7, noisy=True)
            inv_path = td_path / "inventory.json"
            micro_path = td_path / "micro.json"
            out_path = td_path / "session_profile.json"
            inv_path.write_text(json.dumps(inv), encoding="utf-8")
            micro_path.write_text(json.dumps(micro), encoding="utf-8")
            cmd = [
                sys.executable, str(AUDIT_PY),
                "--inventory-json", str(inv_path),
                "--microbench-json", str(micro_path),
                "--output", str(out_path),
                "--allow-warn",
            ]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            profile = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(profile["verdict"]["raw_verdict"], "WARN")
            self.assertEqual(profile["verdict"]["effective_verdict"], "GO")
            self.assertTrue(profile["verdict"]["override"]["applied"])

    def test_cli_nogo_exit_code(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            inv = _base_inventory(gpu_count=0)
            micro = _microbench_result(n=5)
            inv_path = td_path / "inventory.json"
            micro_path = td_path / "micro.json"
            out_path = td_path / "session_profile.json"
            inv_path.write_text(json.dumps(inv), encoding="utf-8")
            micro_path.write_text(json.dumps(micro), encoding="utf-8")
            cmd = [
                sys.executable, str(AUDIT_PY),
                "--inventory-json", str(inv_path),
                "--microbench-json", str(micro_path),
                "--output", str(out_path),
            ]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            profile = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(profile["verdict"]["effective_verdict"], "NO-GO")


if __name__ == "__main__":
    unittest.main()


class TestBashWrapper(unittest.TestCase):
    def test_wrapper_exists_and_is_valid_bash(self):
        self.assertTrue(AUDIT_SH.is_file(), f"Missing {AUDIT_SH}")
        res = subprocess.run(["bash", "-n", str(AUDIT_SH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


class TestColabCellEntrypoint(unittest.TestCase):
    def test_colab_notebook_cell_calls_audit_entrypoint(self):
        notebook = json.loads((COLAB_DIR / "session_audit_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook.get("nbformat"), 4)
        code_src = "".join(
            "".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", ""))
            for c in notebook.get("cells", []) if c.get("cell_type") == "code"
        )
        self.assertIn("sa.run_audit(", code_src)
        self.assertIn("session_profile.json", code_src)
        self.assertIn("allow_warn", code_src)
        self.assertIn("strict", code_src)


class TestReviewRegressions(unittest.TestCase):
    def test_collect_inventory_queries_valid_gpu_fields_and_populates_affinity(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            query_log = td_path / "smi_args.log"
            fake_smi = td_path / "fake_smi"
            fake_smi.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                f"open({str(query_log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                "if any(a.startswith('--query-gpu=') for a in sys.argv[1:]):\n"
                "    print('NVIDIA L4, 550.54.15, 23034, 8.9')\n"
                "else:\n"
                "    print('| NVIDIA-SMI 550.54.15   Driver Version: 550.54.15   CUDA Version: 12.4   |')\n",
                encoding="utf-8",
            )
            fake_smi.chmod(0o755)
            fake_clinfo = td_path / "fake_clinfo"
            fake_clinfo.write_text("#!/bin/sh\necho 'Number of platforms: 1'\n", encoding="utf-8")
            fake_clinfo.chmod(0o755)
            fake_mpi = td_path / "fake_mpi"
            fake_mpi.write_text("#!/bin/sh\necho 'mpicc (Open MPI) 4.1.6'\n", encoding="utf-8")
            fake_mpi.chmod(0o755)

            inv = sa.collect_inventory({
                sa.NVIDIA_SMI_ENV: str(fake_smi),
                sa.CLINFO_ENV: str(fake_clinfo),
                sa.MPICC_ENV: str(fake_mpi),
                sa.MPIRUN_ENV: str(fake_mpi),
            })
            logged = query_log.read_text(encoding="utf-8")
            self.assertNotIn("cuda_version", logged)
            self.assertEqual(inv["gpu"]["devices"][0]["cuda_version"], "12.4")
            self.assertEqual(inv["gpu"]["devices"][0]["compute_cap"], "8.9")
            self.assertIsNotNone(inv["cpu"]["affinity_count"])
            self.assertGreater(inv["cpu"]["affinity_count"], 0)

    def test_diff_profiles_detects_device_driver_and_mpi_version_changes(self):
        prev_inv = _base_inventory()
        curr_inv = _base_inventory()
        curr_inv["gpu"]["devices"][0]["driver_version"] = "550.90.07"
        prev = sa.build_profile(inventory=prev_inv, microbenchmarks=_microbench_result(n=5))
        curr = sa.build_profile(inventory=curr_inv, microbenchmarks=_microbench_result(n=5))
        diff = sa.diff_profiles(prev, curr)
        self.assertFalse(diff["compatible_for_relative_compare"])
        self.assertTrue(any("driver" in n.lower() for n in diff["notes"]))

        curr_inv2 = _base_inventory()
        prev_inv.setdefault("mpi", {})["mpicc_version"] = "Open MPI 4.1.4"
        curr_inv2.setdefault("mpi", {})["mpicc_version"] = "Open MPI 4.1.6"
        prev_inv["mpi"].pop("version", None)
        curr_inv2["mpi"].pop("version", None)
        prev2 = sa.build_profile(inventory=prev_inv, microbenchmarks=_microbench_result(n=5))
        curr2 = sa.build_profile(inventory=curr_inv2, microbenchmarks=_microbench_result(n=5))
        diff2 = sa.diff_profiles(prev2, curr2)
        self.assertFalse(diff2["compatible_for_relative_compare"])
        self.assertTrue(any("mpi" in n.lower() for n in diff2["notes"]))

    def test_opencl_probe_receives_injected_env(self):
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / "probe.py"
            probe.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os\n"
                "print(json.dumps({'meta': {'marker': os.environ.get('TEST_AUDIT_MARKER')}}))\n",
                encoding="utf-8",
            )
            probe.chmod(0o755)
            out = sa.run_opencl_microbenchmark_probe({
                sa.OPENCL_PROBE_ENV: str(probe),
                "TEST_AUDIT_MARKER": "passed-env",
            })
            self.assertEqual(out["meta"].get("marker"), "passed-env")

    def test_builtin_opencl_probe_compile_fallback_and_invocation(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Fake CC that emits an executable printing valid microbenchmark JSON.
            fake_cc = td_path / "fake_cc.py"
            fake_cc.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "assert '-lOpenCL' in args, args\n"
                "out = pathlib.Path(args[args.index('-o') + 1])\n"
                "payload = {'meta': {'probe': 'builtin:colab/opencl_microbench.c', 'warmup': 2, 'repetitions': 5}}\n"
                "for k in " + repr(list(sa.MICROBENCH_KEYS)) + ":\n"
                "    payload[k] = {'samples': [100.0, 101.0, 99.0, 100.5, 100.2]}\n"
                "out.write_text('#!/usr/bin/env python3\\nimport json, sys\\nprint(json.dumps(' + repr(payload) + '))\\n')\n"
                "out.chmod(0o755)\n",
                encoding="utf-8",
            )
            fake_cc.chmod(0o755)
            out = sa.run_opencl_microbenchmark_probe({
                "CC": str(fake_cc),
                "HARMONY_AUDIT_STORAGE_PATH": str(td_path),
            })
            self.assertNotIn("fatal_error", out.get("meta", {}))
            self.assertEqual(out["meta"]["probe"], "builtin:colab/opencl_microbench.c")
            for key in sa.MICROBENCH_KEYS:
                self.assertIn(key, out)

            # Failing compiler yields explicit fatal_error rather than fabricated stats.
            fail_cc = td_path / "fail_cc.sh"
            fail_cc.write_text("#!/bin/sh\necho 'fatal error: CL/cl.h: No such file' >&2\nexit 1\n", encoding="utf-8")
            fail_cc.chmod(0o755)
            err_out = sa.run_opencl_microbenchmark_probe({"CC": str(fail_cc)})
            self.assertIn("CL/cl.h", err_out["meta"]["fatal_error"])

    def test_collect_inventory_parses_space_aligned_clinfo_without_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_smi = td_path / "fake_smi"
            fake_smi.write_text("#!/bin/sh\necho 'Tesla T4, 580.82.07, 15360, 7.5'\n", encoding="utf-8")
            fake_smi.chmod(0o755)
            fake_clinfo = td_path / "fake_clinfo"
            fake_clinfo.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"-l\" ]; then\n"
                "  echo 'Platform #0: NVIDIA CUDA'\n"
                "else\n"
                "  echo '  Platform Name                                   NVIDIA CUDA'\n"
                "  echo '  Platform Name                                   NVIDIA CUDA'\n"
                "  echo '  Platform Version                                OpenCL 3.0 CUDA 13.0.84'\n"
                "  echo '  Device Name                                     Tesla T4'\n"
                "  echo '  Device Type                                     GPU'\n"
                "fi\n",
                encoding="utf-8",
            )
            fake_clinfo.chmod(0o755)
            fake_mpi = td_path / "fake_mpi"
            fake_mpi.write_text("#!/bin/sh\necho 'Open MPI 4.1.6'\n", encoding="utf-8")
            fake_mpi.chmod(0o755)

            inv = sa.collect_inventory({
                sa.NVIDIA_SMI_ENV: str(fake_smi),
                sa.CLINFO_ENV: str(fake_clinfo),
                sa.MPICC_ENV: str(fake_mpi),
                sa.MPIRUN_ENV: str(fake_mpi),
            })
            self.assertEqual(inv["opencl"]["platforms"], [{
                "name": "NVIDIA CUDA",
                "version": "OpenCL 3.0 CUDA 13.0.84",
                "devices": [{"name": "Tesla T4", "type": "GPU"}],
            }])

    def test_collect_inventory_heterogeneous_opencl_gpu_and_cpu(self):
        """Issue #51: Probe OpenCL CPU devices alongside GPU devices gracefully."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_smi = td_path / "fake_smi"
            fake_smi.write_text("#!/bin/sh\necho 'Tesla T4, 580.82.07, 15360, 7.5'\n", encoding="utf-8")
            fake_smi.chmod(0o755)
            fake_clinfo = td_path / "fake_clinfo"
            fake_clinfo.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"-l\" ]; then\n"
                "  echo 'Platform #0: NVIDIA CUDA'\n"
                "  echo ' `-- Device #0: Tesla T4'\n"
                "  echo 'Platform #1: Portable Computing Language'\n"
                "  echo ' `-- Device #0: pthread-cpu'\n"
                "else\n"
                "  echo '  Platform Name                                   NVIDIA CUDA'\n"
                "  echo '  Platform Version                                OpenCL 3.0 CUDA 13.0.84'\n"
                "  echo '  Device Name                                     Tesla T4'\n"
                "  echo '  Device Type                                     GPU'\n"
                "  echo '  Platform Name                                   Portable Computing Language'\n"
                "  echo '  Platform Version                                OpenCL 3.0 PoCL 5.0'\n"
                "  echo '  Device Name                                     pthread-cpu'\n"
                "  echo '  Device Type                                     CPU'\n"
                "fi\n",
                encoding="utf-8",
            )
            fake_clinfo.chmod(0o755)
            fake_mpi = td_path / "fake_mpi"
            fake_mpi.write_text("#!/bin/sh\necho 'Open MPI 4.1.6'\n", encoding="utf-8")
            fake_mpi.chmod(0o755)

            inv = sa.collect_inventory({
                sa.NVIDIA_SMI_ENV: str(fake_smi),
                sa.CLINFO_ENV: str(fake_clinfo),
                sa.MPICC_ENV: str(fake_mpi),
                sa.MPIRUN_ENV: str(fake_mpi),
            })
            opencl = inv["opencl"]
            self.assertTrue(opencl["available"])
            self.assertEqual(len(opencl["platforms"]), 2)
            self.assertEqual(opencl["platforms"][0]["name"], "NVIDIA CUDA")
            self.assertEqual(opencl["platforms"][0]["devices"], [{"name": "Tesla T4", "type": "GPU"}])
            self.assertEqual(opencl["platforms"][1]["name"], "Portable Computing Language")
            self.assertEqual(opencl["platforms"][1]["devices"], [{"name": "pthread-cpu", "type": "CPU"}])

            # Check flat devices, gpu_devices, and cpu_devices lists
            self.assertEqual(len(opencl["devices"]), 2)
            self.assertEqual(len(opencl["gpu_devices"]), 1)
            self.assertEqual(opencl["gpu_devices"][0]["name"], "Tesla T4")
            self.assertEqual(opencl["gpu_devices"][0]["type"], "GPU")
            self.assertEqual(len(opencl["cpu_devices"]), 1)
            self.assertEqual(opencl["cpu_devices"][0]["name"], "pthread-cpu")
            self.assertEqual(opencl["cpu_devices"][0]["type"], "CPU")

            # Verify evaluation with both GPU and CPU OpenCL devices passes without hard failure
            micro = {
                "meta": {"warmup": 1, "repetitions": 5, "device_type": "GPU", "opencl_stack": "NVIDIA CUDA"},
            }
            for k in sa.MICROBENCH_KEYS:
                micro[k] = {"samples": [100.0, 100.5, 99.5, 100.2, 100.1]}
            reasons = sa._hard_failures(inv, micro)
            self.assertEqual(reasons, [])

    def test_collect_inventory_parses_device_type_before_device_name(self):
        """Issue #51: clinfo printing Device Type before Device Name should be parsed correctly."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_smi = td_path / "fake_smi"
            fake_smi.write_text("#!/bin/sh\necho 'Tesla T4, 580.82.07, 15360, 7.5'\n", encoding="utf-8")
            fake_smi.chmod(0o755)
            fake_clinfo = td_path / "fake_clinfo"
            fake_clinfo.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"-l\" ]; then\n"
                "  echo 'Platform #0: Portable Computing Language'\n"
                "else\n"
                "  echo '  Platform Name                                   Portable Computing Language'\n"
                "  echo '  Platform Version                                OpenCL 3.0 PoCL 5.0'\n"
                "  echo '  Device Type                                     CPU'\n"
                "  echo '  Device Name                                     pthread-cpu'\n"
                "fi\n",
                encoding="utf-8",
            )
            fake_clinfo.chmod(0o755)
            fake_mpi = td_path / "fake_mpi"
            fake_mpi.write_text("#!/bin/sh\necho 'Open MPI 4.1.6'\n", encoding="utf-8")
            fake_mpi.chmod(0o755)

            inv = sa.collect_inventory({
                sa.NVIDIA_SMI_ENV: str(fake_smi),
                sa.CLINFO_ENV: str(fake_clinfo),
                sa.MPICC_ENV: str(fake_mpi),
                sa.MPIRUN_ENV: str(fake_mpi),
            })
            opencl = inv["opencl"]
            self.assertEqual(opencl["platforms"][0]["devices"], [{"name": "pthread-cpu", "type": "CPU"}])
            self.assertEqual(len(opencl["cpu_devices"]), 1)
            self.assertEqual(opencl["cpu_devices"][0]["type"], "CPU")

    def test_opencl_probe_passes_device_type_flag(self):
        """Issue #51: Probe accepts --device-type argument and env var."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            probe = td_path / "probe.py"
            probe.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "args = sys.argv[1:]\n"
                "dtype = None\n"
                "if '--device-type' in args:\n"
                "    dtype = args[args.index('--device-type') + 1]\n"
                "print(json.dumps({'meta': {'captured_device_type': dtype}}))\n",
                encoding="utf-8",
            )
            probe.chmod(0o755)

            # Test explicit parameter
            out_cpu = sa.run_opencl_microbenchmark_probe(
                {sa.OPENCL_PROBE_ENV: str(probe)},
                device_type="cpu",
            )
            self.assertEqual(out_cpu["meta"]["captured_device_type"], "cpu")

            # Test env var override
            out_gpu = sa.run_opencl_microbenchmark_probe({
                sa.OPENCL_PROBE_ENV: str(probe),
                sa.OPENCL_DEVICE_TYPE_ENV: "gpu",
            })
            self.assertEqual(out_gpu["meta"]["captured_device_type"], "gpu")

    def test_diff_profiles_detects_microbench_device_type_change(self):
        """Issue #51: diff_profiles reports when microbenchmark device type changes."""
        inv = _base_inventory()
        micro1 = {
            "meta": {"warmup": 1, "repetitions": 5, "device_type": "GPU", "opencl_stack": "NVIDIA CUDA"},
        }
        for k in sa.MICROBENCH_KEYS:
            micro1[k] = {"samples": [100.0, 100.5, 99.5, 100.2, 100.1]}
        prof1 = sa.build_profile(inventory=inv, microbenchmarks=micro1)

        micro2 = {
            "meta": {"warmup": 1, "repetitions": 5, "device_type": "CPU", "opencl_stack": "NVIDIA CUDA"},
        }
        for k in sa.MICROBENCH_KEYS:
            micro2[k] = {"samples": [100.0, 100.5, 99.5, 100.2, 100.1]}
        prof2 = sa.build_profile(inventory=inv, microbenchmarks=micro2)

        diff = sa.diff_profiles(prof1, prof2)
        self.assertFalse(diff["compatible_for_relative_compare"])
        self.assertTrue(any("device type differs" in n.lower() for n in diff["notes"]))

    def test_builtin_opencl_probe_forwards_device_type(self):
        """Issue #51: Builtin probe execution forwards --device-type to compiled binary."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_cc = td_path / "fake_cc.py"
            fake_cc.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "out = pathlib.Path(args[args.index('-o') + 1])\n"
                "out.write_text("
                "'#!/usr/bin/env python3\\n"
                "import json, sys\\n"
                "args = sys.argv[1:]\\n"
                "dtype = args[args.index(\"--device-type\") + 1] if \"--device-type\" in args else \"none\"\\n"
                "payload = {\"meta\": {\"probe\": \"builtin:colab/opencl_microbench.c\", \"device_type\": dtype, \"warmup\": 1, \"repetitions\": 1}}\\n"
                "print(json.dumps(payload))\\n"
                "')\n"
                "out.chmod(0o755)\n",
                encoding="utf-8",
            )
            fake_cc.chmod(0o755)

            out = sa.run_opencl_microbenchmark_probe(
                {"CC": str(fake_cc), "HARMONY_AUDIT_STORAGE_PATH": str(td_path)},
                device_type="cpu",
            )
            self.assertEqual(out["meta"]["device_type"], "cpu")

            out_env = sa.run_opencl_microbenchmark_probe({
                "CC": str(fake_cc),
                "HARMONY_AUDIT_STORAGE_PATH": str(td_path),
                sa.OPENCL_DEVICE_TYPE_ENV: "gpu",
            })
            self.assertEqual(out_env["meta"]["device_type"], "gpu")

    def test_warn_on_throughput_collapse_to_zero_and_p05_zero(self):
        """Issue #48: Collapse to zero in second half or lower tail must trigger WARN."""
        inv = _base_inventory()
        micro_collapse = _microbench_result(n=8, noisy=False)
        for i in range(4, 8):
            micro_collapse["h2d_common_bytes_per_s"]["samples"][i] = 0.0
        heur, verdict, reasons = sa.evaluate_profile(inv, micro_collapse)
        self.assertEqual(verdict, "WARN")
        self.assertIn("HEURISTIC_METRIC_POLARITY", heur)
        self.assertEqual(heur["HEURISTIC_METRIC_POLARITY"]["h2d_common_bytes_per_s"], "higher_is_better")
        self.assertEqual(heur["HEURISTIC_METRIC_POLARITY"]["kernel_launch_us"], "lower_is_better")
        self.assertTrue(any("collapsed_to_zero" in r or "inf" in r for r in reasons), reasons)

        micro_p05_zero = _microbench_result(n=10, noisy=False)
        micro_p05_zero["d2h_common_bytes_per_s"]["samples"][0] = 0.0
        _, verdict_p05, reasons_p05 = sa.evaluate_profile(inv, micro_p05_zero)
        self.assertEqual(verdict_p05, "WARN")
        self.assertTrue(any("median/p05" in r for r in reasons_p05), reasons_p05)

        # Writing the collapsed profile must emit strict RFC 8259 JSON (no Infinity/NaN).
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            inv_path = td_path / "inventory.json"
            micro_path = td_path / "micro.json"
            out_path = td_path / "session_profile.json"
            inv_path.write_text(json.dumps(inv), encoding="utf-8")
            micro_path.write_text(json.dumps(micro_collapse), encoding="utf-8")
            sa.run_audit(
                output=str(out_path),
                inventory_json=str(inv_path),
                microbench_json=str(micro_path),
            )
            raw_json = out_path.read_text(encoding="utf-8")

            def _reject_nonfinite(token: str) -> None:
                raise ValueError(f"Invalid non-finite JSON token: {token}")

            parsed = json.loads(raw_json, parse_constant=_reject_nonfinite)
            self.assertIsNone(parsed["heuristics"]["HEURISTIC_OBSERVED_MAX_DRIFT_RATIO"])
            self.assertEqual(parsed["verdict"]["raw_verdict"], "WARN")

    def test_gpu_and_cpu_dual_probe_ingestion_and_warn(self):
        """Issue #51: Dual GPU+CPU microbenchmark records CPU stats and checks CPU stability."""
        inv = _base_inventory()
        inv["opencl"]["platforms"].append({
            "name": "Portable Computing Language",
            "version": "OpenCL 3.0 PoCL",
            "devices": [{"name": "pthread-Intel(R) Xeon(R)", "type": "CPU"}],
        })
        micro_ok = _microbench_result(n=8, noisy=False)
        micro_ok["cpu"] = {
            "available": True,
            "meta": {"device_type": "CPU", "device_name": "pthread-CPU", "warmup": 1, "repetitions": 8},
            "h2d_common_bytes_per_s": {"samples": _bench_samples(8, base=500.0, spread=2.0)},
            "d2h_common_bytes_per_s": {"samples": _bench_samples(8, base=510.0, spread=2.0)},
            "h2d_pinned_bytes_per_s": {"samples": _bench_samples(8, base=520.0, spread=2.0)},
            "d2h_pinned_bytes_per_s": {"samples": _bench_samples(8, base=530.0, spread=2.0)},
            "kernel_launch_us": {"samples": _bench_samples(8, base=30.0, spread=0.5)},
            "kernel_sync_us": {"samples": _bench_samples(8, base=60.0, spread=0.5)},
        }
        profile_ok = sa.build_profile(inventory=inv, microbenchmarks=micro_ok)
        self.assertEqual(profile_ok["verdict"]["raw_verdict"], "GO")
        self.assertTrue(profile_ok["heuristics"]["HEURISTIC_CPU_PROBE_AVAILABLE"])
        self.assertIn("stats", profile_ok["microbenchmarks"]["cpu"]["h2d_common_bytes_per_s"])
        self.assertIn("HEURISTIC_H2D_COMMON_MEDIAN_BYTES_PER_S", profile_ok["heuristics"])

        # Degrade CPU throughput by 50% in second half -> must trigger WARN tagged cpu.*
        micro_bad_cpu = json.loads(json.dumps(micro_ok))
        for i in range(4, 8):
            micro_bad_cpu["cpu"]["h2d_common_bytes_per_s"]["samples"][i] *= 0.5
        profile_bad = sa.build_profile(inventory=inv, microbenchmarks=micro_bad_cpu)
        self.assertEqual(profile_bad["verdict"]["raw_verdict"], "WARN")
        self.assertTrue(
            any("cpu.h2d_common_bytes_per_s" in r and "drift" in r for r in profile_bad["verdict"]["reasons"]),
            profile_bad["verdict"]["reasons"],
        )

    def test_gpu_only_host_marks_cpu_unavailable_without_nogo(self):
        """Issue #51: GPU-only hosts mark CPU probe unavailable without emitting NO-GO."""
        inv = _base_inventory()
        micro = _microbench_result(n=5, noisy=False)
        micro["cpu"] = {"available": False, "reason": "no OpenCL CPU device detected"}
        profile = sa.build_profile(inventory=inv, microbenchmarks=micro)
        self.assertEqual(profile["verdict"]["raw_verdict"], "GO")
        self.assertFalse(profile["heuristics"]["HEURISTIC_CPU_PROBE_AVAILABLE"])
        self.assertFalse(profile["microbenchmarks"]["cpu"]["available"])
        self.assertIn("no OpenCL CPU", profile["microbenchmarks"]["cpu"]["reason"])
