#!/usr/bin/env python3
"""Continuous low-overhead GPU telemetry collection for comparative Colab runs.

Probes the supported throttle-reason field *before* starting the collector and
passes only the supported one (``clocks_event_reasons.active`` preferred,
``clocks_throttle_reasons.active`` fallback, never both). A single long-running
``nvidia-smi -l 1 -f`` process is used for the whole run -- no per-sample
nvidia-smi spawning.

Designed for offline deterministic testing (no GPU or nvidia-smi dependency):
probe targets and command construction are injectable through parameters and
environment variables.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Throttle-reason fields probed in order. Only the first supported one is ever
# passed to nvidia-smi; both are never combined in a single query.
THROTTLE_FIELDS: Tuple[str, ...] = (
    "clocks_event_reasons.active",
    "clocks_throttle_reasons.active",
)

# Base fields collected every sample (utilization, power, temp, clocks).
TELEMETRY_BASE_FIELDS: Tuple[str, ...] = (
    "timestamp",
    "index",
    "name",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "power.draw",
    "temperature.gpu",
    "clocks.sm",
)

DEFAULT_INTERVAL_S = 1
DEFAULT_SOURCE = "nvidia-smi"

ENV_NVIDIA_SMI = "HARMONY_NVIDIA_SMI"
ENV_TELEMETRY_INTERVAL = "HARMONY_TELEMETRY_INTERVAL_S"
ENV_TELEMETRY_SOURCE = "HARMONY_TELEMETRY_SOURCE"


def _run_probe(nvidia_smi: str, args: Sequence[str], timeout_s: float) -> str:
    """Run a single nvidia-smi probe invocation; return combined output."""
    try:
        proc = subprocess.run(
            [nvidia_smi, *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
        return f"__PROBE_ERROR__: {exc}"
    return (proc.stdout or "") + (proc.stderr or "")


def _field_value_supported(output: str, field: str) -> bool:
    """Return True when the probe output carries a real value for ``field``.

    nvidia-smi reports unsupported query fields as the literal ``Not Supported``
    (or leaves them empty). A supported field yields a concrete token in the
    field's own column (located via the header row).
    """
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    header: Optional[List[str]] = None
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if header is None:
            header = parts
            if field not in header:
                # Not a query echo for this field; keep scanning for a header.
                continue
            continue
        # Data row: check the field's own column.
        if header is not None and field in header:
            idx = header.index(field)
            if idx < len(parts):
                low = parts[idx].lower()
                if low not in ("not supported", "n/a", "na", "", "unknown"):
                    return True
    return False


def probe_supported_throttle_field(
    nvidia_smi: Optional[str] = None,
    timeout_s: float = 10.0,
) -> Optional[str]:
    """Return the first throttle-reason field supported by the driver.

    Probes each candidate field with a single-iteration nvidia-smi query and
    returns the first one that reports a real value. Returns ``None`` when no
    candidate is supported or nvidia-smi is unavailable, in which case the
    caller should disable telemetry or fall back to pynvml.
    """
    smi = nvidia_smi or os.environ.get(ENV_NVIDIA_SMI, "nvidia-smi")
    query_fields = ",".join(["timestamp", "index", "name"] + list(THROTTLE_FIELDS))
    # Probe each candidate individually so an unsupported field does not poison
    # the whole query.
    for field in THROTTLE_FIELDS:
        output = _run_probe(
            smi,
            ["--query-gpu=" + ",".join(["timestamp", "index", "name", field]),
             "--format=csv", "-l", "1"],
            timeout_s,
        )
        if output.startswith("__PROBE_ERROR__"):
            continue
        if _field_value_supported(output, field):
            return field
    return None


def build_nvidia_smi_telemetry_cmd(
    nvidia_smi: str,
    output_path: str,
    interval_s: int = DEFAULT_INTERVAL_S,
    throttle_field: Optional[str] = None,
    extra_fields: Optional[Sequence[str]] = None,
) -> List[str]:
    """Build the single long-running nvidia-smi telemetry command.

    The command streams to ``output_path`` at ``interval_s`` cadence using
    ``-l 1 -f``. Only one throttle-reason field (if any) is included.
    """
    fields = list(TELEMETRY_BASE_FIELDS)
    if extra_fields:
        for f in extra_fields:
            if f not in fields:
                fields.append(f)
    if throttle_field and throttle_field not in fields:
        fields.append(throttle_field)
    return [
        nvidia_smi,
        "--query-gpu=" + ",".join(fields),
        "--format=csv",
        "-l",
        str(interval_s),
        "-f",
        output_path,
    ]


def telemetry_metadata(
    source: str = DEFAULT_SOURCE,
    interval_s: int = DEFAULT_INTERVAL_S,
    throttle_field: Optional[str] = None,
    artifact_path: Optional[str] = None,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Return the telemetry metadata block recorded in the manifest/artifact."""
    return {
        "enabled": bool(enabled),
        "source": source,
        "interval_s": int(interval_s),
        "throttle_field": throttle_field,
        "throttle_fields_probed": list(THROTTLE_FIELDS),
        "artifact_path": artifact_path,
        "note": "Single continuous nvidia-smi collector; no per-sample nvidia-smi spawning.",
    }


def shlex_join(cmd: Sequence[str]) -> str:
    """Return a human-readable shell rendering of a command (for logging only)."""
    return " ".join(shlex.quote(str(c)) for c in cmd)


def start_telemetry(cmd: Sequence[str]) -> "subprocess.Popen[str]":
    """Start the telemetry collector as a single long-running background process."""
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return proc


def stop_telemetry(proc: Optional["subprocess.Popen[str]"]) -> None:
    """Stop a telemetry collector process gracefully (SIGTERM then wait)."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
