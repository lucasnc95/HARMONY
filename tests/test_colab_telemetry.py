"""Hermetic offline tests for colab/telemetry_collector.py.

No GPU or nvidia-smi is required: probe targets are exercised through a fake
``nvidia-smi`` script whose output is controlled per test.
"""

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

import telemetry_collector as tc  # noqa: E402


def write_fake_smi(tmpdir: Path, field_outputs: dict) -> Path:
    """Write a fake nvidia-smi that returns per-field probe output.

    ``field_outputs`` maps a throttle field to either a data line (supported)
    or the literal "Not Supported" (unsupported). Queries not matching a known
    field return an empty body.
    """
    outputs_literal = repr(dict(field_outputs))
    smi = tmpdir / "fake_nvidia_smi"
    lines = [
        "#!/usr/bin/env python3",
        "import sys",
        "args = sys.argv[1:]",
        "field_outputs = " + outputs_literal,
        'query = next((a.split("=", 1)[1] for a in args if a.startswith("--query-gpu=")), "")',
        'fields = [f.strip() for f in query.split(",")]',
        "print('timestamp,index,name,' + ','.join(f for f in fields if f not in ('timestamp','index','name')))",
        "",
        "for field in fields:",
        "    if field in ('timestamp','index','name'):",
        "        continue",
        "    val = field_outputs.get(field, 'Not Supported')",
        "    print(f'2026-12-21T00:00:00Z,0,GPU,{val}')",
        "",
    ]
    smi.write_text("\n".join(lines), encoding="utf-8")
    smi.chmod(0o755)
    return smi


class TestThrottleFieldProbe(unittest.TestCase):
    """The runner must probe and pass exactly one supported throttle field."""

    def test_returns_preferred_event_reasons_field_when_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            smi = write_fake_smi(
                Path(tmp),
                {"clocks_event_reasons.active": "Active Clocks Throttle",
                 "clocks_throttle_reasons.active": "Not Supported"},
            )
            field = tc.probe_supported_throttle_field(nvidia_smi=str(smi))
            self.assertEqual(field, "clocks_event_reasons.active")

    def test_falls_back_to_throttle_reasons_when_event_reasons_unsupported(self):
        with tempfile.TemporaryDirectory() as tmp:
            smi = write_fake_smi(
                Path(tmp),
                {"clocks_event_reasons.active": "Not Supported",
                 "clocks_throttle_reasons.active": "SW Thermal Throttle"},
            )
            field = tc.probe_supported_throttle_field(nvidia_smi=str(smi))
            self.assertEqual(field, "clocks_throttle_reasons.active")

    def test_returns_none_when_neither_field_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            smi = write_fake_smi(
                Path(tmp),
                {"clocks_event_reasons.active": "Not Supported",
                 "clocks_throttle_reasons.active": "Not Supported"},
            )
            field = tc.probe_supported_throttle_field(nvidia_smi=str(smi))
            self.assertIsNone(field)

    def test_returns_none_when_nvidia_smi_missing(self):
        field = tc.probe_supported_throttle_field(nvidia_smi="/definitely/does/not/exist/nvidia-smi")
        self.assertIsNone(field)

    def test_probe_command_is_single_shot_without_loop_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            args_log = tmp_path / "args.log"
            smi = tmp_path / "fake_nvidia_smi"
            smi.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                f"open({str(args_log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                "print('warning: driver note')\n"
                "print('timestamp,index,name,clocks_event_reasons.active')\n"
                "print('2026-12-21T00:00:00Z,0,GPU,0x0')\n",
                encoding="utf-8",
            )
            smi.chmod(0o755)
            field = tc.probe_supported_throttle_field(nvidia_smi=str(smi))
            self.assertEqual(field, "clocks_event_reasons.active")
            recorded = args_log.read_text(encoding="utf-8")
            self.assertNotIn("-l ", recorded, "probe must not pass streaming -l loop flag")

    def test_field_value_supported_ignores_leading_non_header_lines(self):
        output = (
            "WARNING: some preamble line\n"
            "timestamp,index,name,clocks_throttle_reasons.active\n"
            "2026-12-21T00:00:00Z,0,GPU,0x0000000000000000\n"
        )
        self.assertTrue(tc._field_value_supported(output, "clocks_throttle_reasons.active"))


class TestTelemetryCommandConstruction(unittest.TestCase):
    """The telemetry command must stream via -l 1 -f with a single throttle field."""

    def test_cmd_uses_single_throttle_field_never_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hardware_telemetry.log"
            cmd = tc.build_nvidia_smi_telemetry_cmd(
                nvidia_smi="/fake/nvidia-smi",
                output_path=str(out),
                interval_s=1,
                throttle_field="clocks_event_reasons.active",
            )
            self.assertEqual(cmd[0], "/fake/nvidia-smi")
            self.assertIn("-l", cmd)
            self.assertEqual(cmd[cmd.index("-l") + 1], "1")
            self.assertIn("-f", cmd)
            self.assertEqual(cmd[cmd.index("-f") + 1], str(out))
            self.assertIn("--format=csv", cmd)
            query = next(a for a in cmd if a.startswith("--query-gpu="))
            # Exactly one throttle-reason field present.
            n_event = query.count("clocks_event_reasons.active")
            n_throttle = query.count("clocks_throttle_reasons.active")
            self.assertEqual(n_event + n_throttle, 1, "must never include both throttle fields")
            # Base fields present.
            for base in ("utilization.gpu", "utilization.memory", "memory.used",
                         "power.draw", "temperature.gpu", "clocks.sm"):
                self.assertIn(base, query)

    def test_cmd_omits_throttle_field_when_none_probed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tel.log"
            cmd = tc.build_nvidia_smi_telemetry_cmd(
                nvidia_smi="nvidia-smi", output_path=str(out), interval_s=2,
                throttle_field=None,
            )
            query = next(a for a in cmd if a.startswith("--query-gpu="))
            self.assertNotIn("clocks_event_reasons.active", query)
            self.assertNotIn("clocks_throttle_reasons.active", query)
            self.assertEqual(cmd[cmd.index("-l") + 1], "2")

    def test_metadata_records_field_interval_and_source(self):
        meta = tc.telemetry_metadata(
            source="nvidia-smi", interval_s=1,
            throttle_field="clocks_event_reasons.active",
            artifact_path="/runs/hardware_telemetry.log", enabled=True,
        )
        self.assertTrue(meta["enabled"])
        self.assertEqual(meta["source"], "nvidia-smi")
        self.assertEqual(meta["interval_s"], 1)
        self.assertEqual(meta["throttle_field"], "clocks_event_reasons.active")
        self.assertEqual(meta["artifact_path"], "/runs/hardware_telemetry.log")
        self.assertEqual(meta["throttle_fields_probed"],
                         ["clocks_event_reasons.active", "clocks_throttle_reasons.active"])


class TestStartStopTelemetry(unittest.TestCase):
    """start_telemetry/stop_telemetry manage a single background process."""

    def test_start_stop_runs_command_and_terminates(self):
        import time as _time

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            marker = tmp_path / "tel_ran"
            script = tmp_path / "slow_cmd.py"
            script.write_text(
                "import time, pathlib\n"
                f"pathlib.Path({str(marker)!r}).touch()\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            proc = tc.start_telemetry([sys.executable, str(script)])
            self.assertIsNotNone(proc)
            self.assertIsNone(proc.poll(), "telemetry process should be running after start")
            _time.sleep(0.3)
            self.assertTrue(marker.exists(), "telemetry process should have executed the command")
            tc.stop_telemetry(proc)
            self.assertIsNotNone(proc.poll(), "telemetry process should be terminated after stop")


if __name__ == "__main__":
    unittest.main()
