#!/usr/bin/env python3
"""Discover-first metrics extraction for comparative Pre-Cluster Validation.

The ``discover`` command inspects real workload artifacts (execution reports,
timing CSVs, step CSVs, logs, and sample metadata) and classifies each measured
field as available, derivable, or unavailable for every frozen workload. The
classification is written as JSON so the normalized schema can be checked
against observed fields before it is used.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0"
ALL_WORKLOADS: Tuple[str, ...] = (
    "his", "ocean", "lu", "map", "cardiac", "kneighbor", "leanmd",
)
METRICS: Tuple[str, ...] = (
    "wall_time_s",
    "loop_time_s",
    "peak_step_time_s",
    "migration_count",
    "bytes_moved",
    "migration_time_s",
    "verification_status",
    "verification_detail",
)
SAMPLE_CSV_COLUMNS: Tuple[str, ...] = (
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
IDENTITY_COLUMNS: Tuple[str, ...] = SAMPLE_CSV_COLUMNS[:15]
STATUSES: Tuple[str, ...] = ("available", "derivable", "unavailable")
_STATUS_RANK = {status: index for index, status in enumerate(STATUSES)}

_REPORT_NAMES = ("report.csv", "report_csv.csv")
_STEP_NAMES = ("steps.csv", "output.csv", "step_times.csv")
_LOG_PATTERN = re.compile(r"total_time_s|loop_time_s|num_rebalances")
_SUMMARY_PATTERN = re.compile(
    r"total_time_s=([0-9.eE+-]+).*?loop_time_s=([0-9.eE+-]+).*?num_rebalances=(\d+)",
    re.DOTALL,
)


def _read_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_text(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _parse_tagged_csv(path: Optional[Path]) -> Dict[str, List[Dict[str, str]]]:
    if path is None:
        return {}
    sections: Dict[str, List[Dict[str, str]]] = {}
    columns: Dict[str, List[str]] = {}
    try:
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            for row in csv.reader(handle):
                if not row:
                    continue
                tag = row[0].strip()
                if tag.startswith("#"):
                    columns[tag[1:]] = [value.strip() for value in row[1:]]
                elif tag in columns:
                    record = dict(zip(columns[tag], row[1:]))
                    sections.setdefault(tag, []).append(record)
    except OSError:
        return {}
    return sections


def _parse_step_csv(path: Optional[Path]) -> List[Dict[str, str]]:
    if path is None:
        return []
    try:
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "step_time_s" not in reader.fieldnames:
                return []
            return [dict(row) for row in reader]
    except OSError:
        return []


def _workload_in_text(text: Any) -> Optional[str]:
    if not isinstance(text, str) or not text:
        return None
    lowered = text.lower()
    for workload in ALL_WORKLOADS:
        pattern = rf"(?<![a-z0-9]){re.escape(workload)}(?![a-z])"
        if re.search(pattern, lowered):
            return workload
    return None


def _infer_workload(group: Path, root: Path, meta: Dict[str, Any], execution_report: Dict[str, Any], log_text: str) -> Optional[str]:
    try:
        parts = group.relative_to(root).parts
    except ValueError:
        parts = group.parts
    candidates = [*parts, meta.get("workload"), (execution_report.get("application") or {}).get("name"), log_text]
    for candidate in candidates:
        workload = _workload_in_text(candidate)
        if workload is not None:
            return workload
    return None


def _discover_groups(root: Path) -> List[Tuple[Optional[str], Path, Dict[str, Any]]]:
    groups: Dict[Path, Dict[str, Any]] = {}
    if not root.is_dir():
        return []

    def add(path: Path, key: str) -> None:
        groups.setdefault(path.parent, {})[key] = path

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        name = path.name.lower()
        if name.startswith("meta") and name.endswith(".json"):
            add(path, "meta")
        elif name.startswith("execution_report") and name.endswith(".json"):
            add(path, "execution_report")
        elif name in _REPORT_NAMES or (name.endswith("_report.csv")):
            add(path, "report")
        elif name in _STEP_NAMES or (name.endswith(".csv") and "step" in name):
            add(path, "steps")
        elif name.endswith(".log") and _LOG_PATTERN.search(_read_text(path)):
            add(path, "log")

    observations: List[Tuple[Optional[str], Path, Dict[str, Any]]] = []
    for group, paths in sorted(groups.items()):
        meta = _read_json(paths["meta"]) if "meta" in paths else None
        execution_report = _read_json(paths["execution_report"]) if "execution_report" in paths else None
        log_text = _read_text(paths["log"]) if "log" in paths else ""
        observation: Dict[str, Any] = {
            "meta": meta or {},
            "execution_report": execution_report or {},
            "log": log_text,
            "report": _parse_tagged_csv(paths["report"]) if "report" in paths else {},
            "steps": _parse_step_csv(paths["steps"]) if "steps" in paths else [],
            "artifact_paths": {key: str(path) for key, path in paths.items()},
            "sources": {},
        }
        workload = _infer_workload(group, root, observation["meta"], observation["execution_report"], log_text)
        observations.append((workload, group, observation))
    return observations


def _record_sources(observation: Dict[str, Any], metric: str, status: str, sources: Iterable[str]) -> None:
    bucket = observation["sources"].setdefault(metric, {})
    for source in sources:
        previous = bucket.get(source)
        if previous is None or _STATUS_RANK[status] < _STATUS_RANK[previous]:
            bucket[source] = status


def _classify_observation(observation: Dict[str, Any]) -> None:
    execution_report = observation["execution_report"]
    run = execution_report.get("run") or {}
    application = execution_report.get("application") or {}

    if run.get("wall_s") is not None:
        _record_sources(observation, "wall_time_s", "available", ["execution_report.run.wall_s"])
    if run.get("balancing_applied") is not None:
        _record_sources(observation, "migration_count", "available", ["execution_report.run.balancing_applied"])
    if run.get("bytes_migrated") is not None:
        _record_sources(observation, "bytes_moved", "available", ["execution_report.run.bytes_migrated"])
    if run.get("migration_s") is not None:
        _record_sources(observation, "migration_time_s", "available", ["execution_report.run.migration_s"])

    peak_sources: List[str] = []
    for interval in execution_report.get("intervals") or []:
        if all(interval.get(key) is not None for key in ("wall_s", "first_iteration", "last_iteration")):
            peak_sources.append("execution_report.intervals.wall_s_per_iteration")
            break
    for balance in execution_report.get("balancing") or []:
        if balance.get("iteration_s_before") is not None or balance.get("iteration_s_after") is not None:
            peak_sources.append("execution_report.balancing.iteration_s")
            break
    if peak_sources:
        _record_sources(observation, "peak_step_time_s", "derivable", sorted(set(peak_sources)))

    report = observation["report"]
    run_rows = report.get("run") or []
    if run_rows and run_rows[0].get("wall_s") not in (None, ""):
        _record_sources(observation, "wall_time_s", "available", ["report_csv.#run.wall_s"])
    if run_rows and run_rows[0].get("bytes_moved") not in (None, ""):
        _record_sources(observation, "bytes_moved", "available", ["report_csv.#run.bytes_moved"])
    if run_rows and any(run_rows[0].get(key) not in (None, "") for key in ("balance_attempts_applied", "warmup_probes_applied")):
        _record_sources(observation, "migration_count", "available", ["report_csv.#run.applied_counts"])
    balance_rows = report.get("balance") or []
    if any(row.get("applied") not in (None, "", "0") for row in balance_rows):
        _record_sources(observation, "migration_count", "derivable", ["report_csv.#balance.applied"])
    if any(row.get("bytes_moved") not in (None, "") for row in balance_rows):
        _record_sources(observation, "bytes_moved", "derivable", ["report_csv.#balance.bytes_moved"])
    if any(row.get("migration_s") not in (None, "") for row in balance_rows):
        _record_sources(observation, "migration_time_s", "derivable", ["report_csv.#balance.migration_s"])
    if any(row.get(key) not in (None, "") for row in balance_rows for key in ("iteration_s_before", "iteration_s_after")):
        _record_sources(observation, "peak_step_time_s", "derivable", ["report_csv.#balance.iteration_s"])

    steps = observation["steps"]
    if steps and any(row.get("step_time_s") not in (None, "") for row in steps):
        _record_sources(observation, "peak_step_time_s", "derivable", ["steps.csv.step_time_s"])
    if steps and any(row.get("rebalanced") not in (None, "", "0") for row in steps):
        _record_sources(observation, "migration_count", "derivable", ["steps.csv.rebalanced"])

    log_text = observation["log"]
    summary = _SUMMARY_PATTERN.search(log_text)
    if summary:
        _record_sources(observation, "wall_time_s", "available", ["log.total_time_s"])
        _record_sources(observation, "loop_time_s", "available", ["log.loop_time_s"])
        _record_sources(observation, "migration_count", "available", ["log.num_rebalances"])
    else:
        for metric, source, pattern in (
            ("wall_time_s", "log.total_time_s", r"total_time_s=\s*[0-9.eE+-]+"),
            ("loop_time_s", "log.loop_time_s", r"loop_time_s=\s*[0-9.eE+-]+"),
            ("migration_count", "log.num_rebalances", r"num_rebalances=\s*\d+"),
        ):
            if re.search(pattern, log_text):
                _record_sources(observation, metric, "available", [source])

    verification_sources: List[str] = []
    meta = observation["meta"]
    if meta.get("exit_code") is not None:
        verification_sources.append("meta.json.exit_code")
    if (application.get("results") or {}):
        verification_sources.append("execution_report.application.results")
    if re.search(r"verification failed|non-finite|\bnan detected\b", log_text, re.IGNORECASE):
        verification_sources.append("log.verification_failure")
    if verification_sources:
        _record_sources(observation, "verification_status", "derivable", verification_sources)
        _record_sources(observation, "verification_detail", "derivable", verification_sources)


def _safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        number = _safe_float(value)
        return int(number) if number is not None and number.is_integer() else None


def _format_value(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.9g}"
    return str(value)


def _artifact_path(artifacts: Dict[str, Any], keys: Sequence[str], root: Optional[Path]) -> Optional[Path]:
    for key in keys:
        raw = artifacts.get(key)
        if not raw:
            continue
        path = Path(str(raw))
        if not path.is_absolute() and root is not None:
            path = root / path
        return path
    return None


def _peak_candidates(
    execution_report: Dict[str, Any],
    report: Dict[str, List[Dict[str, str]]],
    steps: List[Dict[str, str]],
) -> List[float]:
    candidates: List[float] = []
    for interval in execution_report.get("intervals") or []:
        wall_s = _safe_float(interval.get("wall_s"))
        first = _safe_int(interval.get("first_iteration"))
        last = _safe_int(interval.get("last_iteration"))
        if wall_s is not None and first is not None and last is not None and last >= first:
            candidates.append(wall_s / float(last - first + 1))
    for balance in list(execution_report.get("balancing") or []) + list(report.get("balance") or []):
        for key in ("iteration_s_before", "iteration_s_after"):
            value = _safe_float(balance.get(key))
            if value is not None and value > 0.0:
                candidates.append(value)
    for row in steps:
        value = _safe_float(row.get("step_time_s"))
        if value is not None:
            candidates.append(value)
    return candidates


def _applied_count(
    execution_report: Dict[str, Any],
    report: Dict[str, List[Dict[str, str]]],
    steps: List[Dict[str, str]],
    log_text: str,
) -> Optional[int]:
    direct = _safe_int((execution_report.get("run") or {}).get("balancing_applied"))
    if direct is not None:
        return direct
    run_rows = report.get("run") or []
    if run_rows:
        probes = _safe_int(run_rows[0].get("warmup_probes_applied"))
        attempts = _safe_int(run_rows[0].get("balance_attempts_applied"))
        if probes is not None and attempts is not None:
            return probes + attempts
    summary = _SUMMARY_PATTERN.search(log_text)
    if summary:
        return int(summary.group(3))
    applied_rows = [row for row in report.get("balance") or [] if str(row.get("applied", "0")).strip() in ("1", "true")]
    if applied_rows:
        return len(applied_rows)
    rebalanced = sum(1 for row in steps if str(row.get("rebalanced", "0")).strip() in ("1", "true"))
    return rebalanced or None


def _bytes_moved(execution_report: Dict[str, Any], report: Dict[str, List[Dict[str, str]]]) -> Optional[int]:
    direct = _safe_int((execution_report.get("run") or {}).get("bytes_migrated"))
    if direct is not None:
        return direct
    run_rows = report.get("run") or []
    if run_rows:
        value = _safe_int(run_rows[0].get("bytes_moved"))
        if value is not None:
            return value
    applied_rows = [row for row in report.get("balance") or [] if str(row.get("applied", "0")).strip() in ("1", "true")]
    values = [_safe_int(row.get("bytes_moved")) for row in applied_rows]
    if values and all(value is not None for value in values):
        return sum(value or 0 for value in values)
    return None


def _migration_time(
    execution_report: Dict[str, Any], report: Dict[str, List[Dict[str, str]]]
) -> Optional[float]:
    direct = _safe_float((execution_report.get("run") or {}).get("migration_s"))
    if direct is not None:
        return direct
    applied_rows = [row for row in report.get("balance") or [] if str(row.get("applied", "0")).strip() in ("1", "true")]
    values = [_safe_float(row.get("migration_s")) for row in applied_rows]
    if values and all(value is not None for value in values):
        return sum(value or 0.0 for value in values)
    return None


def classify_verification(
    exit_code: Optional[int],
    log_text: str,
    results: Dict[str, Any],
    *,
    missing_exit_detail: Optional[str] = None,
) -> Tuple[str, str]:
    """Classify numerical verification status as PASS, FAIL, or UNVERIFIED.

    Shared by metrics_extract and comparative_summary so rules and detail formatting
    cannot diverge. Reserves PASS for explicit quantitative passes (or clean
    exit_code=0 without checksum-only/non-pass Verification markers).
    """
    detail_parts = [
        f"{key}={results[key]}"
        for key in ("Verification", "Checksum", "Conduction velocity", "Activated cells")
        if results.get(key) not in (None, "")
    ]
    log_checksum_match = re.search(r"\bChecksum=([0-9a-zA-Z._+-]+)", log_text, re.IGNORECASE)
    if not results.get("Checksum") and log_checksum_match:
        detail_parts.append(f"Checksum={log_checksum_match.group(1)}")
    if exit_code is not None:
        detail_parts.append(f"exit_code={exit_code}")
    verification_text = str(results.get("Verification", ""))
    failed_log = bool(re.search(r"verification failed|non-finite|\bnan detected\b", log_text, re.IGNORECASE))
    failed_result = "failed" in verification_text.lower()
    if (exit_code is not None and exit_code != 0) or failed_result or failed_log:
        return "FAIL", "; ".join(detail_parts) if detail_parts else "log reported verification failure or non-finite value"
    has_checksum = bool(results.get("Checksum")) or bool(log_checksum_match)
    has_explicit_pass = bool(re.search(r"\b(pass|passed)\b", verification_text, re.IGNORECASE)) or bool(
        re.search(r"\bverification\s*[:=]?\s*pass(ed)?\b", log_text, re.IGNORECASE)
    )
    if has_checksum and not has_explicit_pass:
        return "UNVERIFIED", "; ".join(detail_parts) if detail_parts else "checksum without verified baseline"
    if verification_text and not has_explicit_pass:
        return "UNVERIFIED", "; ".join(detail_parts) if detail_parts else verification_text
    if exit_code == 0:
        return "PASS", "; ".join(detail_parts) if detail_parts else "exit_code=0"
    if detail_parts:
        return "UNVERIFIED", "; ".join(detail_parts)
    return "UNVERIFIED", missing_exit_detail or ""


def _verification(
    execution_report: Dict[str, Any], log_text: str, exit_code: Optional[int]
) -> Tuple[str, str]:
    results = (execution_report.get("application") or {}).get("results") or {}
    return classify_verification(exit_code, log_text, results)


def _normalize_sample(
    sample: Dict[str, Any],
    inputs_root: Optional[Path],
) -> Dict[str, Any]:
    artifacts = sample.get("artifacts") or {}
    meta = _read_json(_artifact_path(artifacts, ("meta_json", "meta"), inputs_root)) or {}
    execution_report = _read_json(_artifact_path(artifacts, ("execution_report", "execution_json"), inputs_root)) or {}
    report = _parse_tagged_csv(_artifact_path(artifacts, ("report_csv", "report"), inputs_root))
    steps = _parse_step_csv(_artifact_path(artifacts, ("output_csv", "steps_csv", "steps"), inputs_root))
    log_text = _read_text(_artifact_path(artifacts, ("log", "run_log"), inputs_root))

    run = execution_report.get("run") or {}
    report_run_rows = report.get("run") or []
    report_run = report_run_rows[0] if report_run_rows else {}
    peak = _peak_candidates(execution_report, report, steps)
    exit_code = _safe_int(meta.get("exit_code"))
    verification_status, verification_detail = _verification(execution_report, log_text, exit_code)

    wall_time_s = _safe_float(run.get("wall_s"))
    if wall_time_s is None:
        wall_time_s = _safe_float(report_run.get("wall_s"))
    if wall_time_s is None:
        summary = _SUMMARY_PATTERN.search(log_text)
        wall_time_s = _safe_float(summary.group(1)) if summary else None

    loop_time_s = None
    summary = _SUMMARY_PATTERN.search(log_text)
    if summary:
        loop_time_s = _safe_float(summary.group(2))
    else:
        loop_match = re.search(r"loop_time_s\s*[=:]\s*([0-9.eE+-]+)", log_text)
        loop_time_s = _safe_float(loop_match.group(1)) if loop_match else None

    values: Dict[str, Any] = {
        "wall_time_s": wall_time_s,
        "loop_time_s": loop_time_s,
        "peak_step_time_s": max(peak) if peak else None,
        "migration_count": _applied_count(execution_report, report, steps, log_text),
        "bytes_moved": _bytes_moved(execution_report, report),
        "migration_time_s": _migration_time(execution_report, report),
        "verification_status": verification_status,
        "verification_detail": verification_detail,
        "exit_code": exit_code,
    }
    row: Dict[str, str] = {}
    for column in IDENTITY_COLUMNS:
        value = sample.get(column)
        if value in (None, "") and column in meta:
            value = meta.get(column)
        if column == "timed":
            value = bool(value) if value not in (None, "") else None
        row[column] = _format_value(value)
    for metric in METRICS:
        row[metric] = _format_value(values.get(metric))
    row["exit_code"] = _format_value(exit_code)

    missing_metrics = [metric for metric in METRICS if row.get(metric) == "NA"]
    return {"row": row, "missing_metrics": missing_metrics}


def _samples_from_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    data = _read_json(manifest_path)
    if data is None:
        raise ValueError(f"Could not read comparative manifest: {manifest_path}")
    samples = data.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"Comparative manifest has no samples list: {manifest_path}")
    return [sample for sample in samples if isinstance(sample, dict)]


def _samples_from_root(root: Path) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for workload, group, observation in _discover_groups(root):
        meta = observation["meta"]
        paths = observation["artifact_paths"]
        sample_id = str(meta.get("sample_id") or "")
        if not sample_id:
            try:
                sample_id = group.relative_to(root).as_posix().replace("/", "_")
            except ValueError:
                sample_id = group.name
        samples.append({
            "sample_id": sample_id,
            "workload": workload or "NA",
            "phase": meta.get("phase", "timed"),
            "timed": meta.get("timed", True),
            "variant": meta.get("variant", "current"),
            "git_ref": meta.get("git_ref", "HEAD"),
            "policy": meta.get("policy", "NA"),
            "algo": meta.get("algo", "NA"),
            "ranks": meta.get("ranks", "NA"),
            "device": meta.get("device", "NA"),
            "order_mode": meta.get("order_mode", "NA"),
            "repetition": meta.get("repetition", "NA"),
            "aba_slot": meta.get("aba_slot", ""),
            "seed": meta.get("seed", "NA"),
            "run_index": meta.get("run_index", len(samples)),
            "artifacts": paths,
        })
    return samples


def normalize_outputs(
    *,
    inputs_root: Any = None,
    manifest_path: Any = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    root = Path(inputs_root) if inputs_root else None
    if manifest_path:
        samples = _samples_from_manifest(Path(manifest_path))
    elif root and root.is_dir():
        samples = _samples_from_root(root)
    else:
        raise ValueError("Provide --manifest or an existing --inputs-root")

    discovery = build_discovery(root) if root and root.is_dir() else {
        "schema_version": SCHEMA_VERSION,
        "workloads": list(ALL_WORKLOADS),
        "metrics": list(METRICS),
        "statuses": list(STATUSES),
        "per_workload": {},
    }

    rows: List[Dict[str, str]] = []
    seen_ids = set()
    missing_by_sample: Dict[str, List[str]] = {}
    missing_by_workload: Dict[str, List[str]] = {workload: [] for workload in ALL_WORKLOADS}
    for sample in samples:
        if sample.get("phase") == "warmup" or sample.get("timed") is False:
            continue
        result = _normalize_sample(sample, root)
        row = result["row"]
        sample_id = row["sample_id"]
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in normalized outputs: {sample_id}")
        seen_ids.add(sample_id)
        rows.append(row)
        missing_by_sample[sample_id] = result["missing_metrics"]
        workload = row["workload"]
        for metric in result["missing_metrics"]:
            if metric not in missing_by_workload.setdefault(workload, []):
                missing_by_workload[workload].append(metric)

    metrics_manifest = {
        "schema_version": SCHEMA_VERSION,
        "sample_columns": list(SAMPLE_CSV_COLUMNS),
        "sample_count": len(rows),
        "discovery": discovery,
        "missing_metrics": {
            "by_sample": missing_by_sample,
            "by_workload": {
                workload: sorted(values, key=METRICS.index)
                for workload, values in sorted(missing_by_workload.items())
            },
        },
    }
    return rows, metrics_manifest


def build_discovery(inputs_root: Any) -> Dict[str, Any]:
    root = Path(inputs_root)
    per_workload: Dict[str, Any] = {}
    for workload in ALL_WORKLOADS:
        per_workload[workload] = {
            "sample_count": 0,
            "metrics": {
                metric: {"status": "unavailable", "sources": []} for metric in METRICS
            },
        }

    for workload, _group, observation in _discover_groups(root):
        if workload not in per_workload:
            continue
        _classify_observation(observation)
        entry = per_workload[workload]
        entry["sample_count"] += 1
        for metric in METRICS:
            target = entry["metrics"][metric]
            sources = observation["sources"].get(metric, {})
            for source, status in sources.items():
                if source not in target["sources"]:
                    target["sources"].append(source)
                if _STATUS_RANK[status] < _STATUS_RANK[target["status"]]:
                    target["status"] = status
            target["sources"].sort()

    return {
        "schema_version": SCHEMA_VERSION,
        "workloads": list(ALL_WORKLOADS),
        "metrics": list(METRICS),
        "statuses": list(STATUSES),
        "per_workload": per_workload,
    }


def _cmd_discover(args: argparse.Namespace) -> int:
    discovery = build_discovery(args.inputs_root)
    payload = json.dumps(discovery, indent=2) + "\n"
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


def _cmd_normalize(args: argparse.Namespace) -> int:
    rows, metrics_manifest = normalize_outputs(
        inputs_root=args.inputs_root or None,
        manifest_path=args.manifest or None,
    )
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SAMPLE_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    manifest_path = Path(args.manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_manifest["sample_csv"] = str(csv_path)
    manifest_path.write_text(json.dumps(metrics_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Normalized {len(rows)} real execution(s) -> {csv_path}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover and normalize metrics from frozen workload outputs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    discover_p = sub.add_parser(
        "discover",
        aliases=["inspect"],
        help="Classify observed metrics for all frozen workloads.",
    )
    discover_p.add_argument("--inputs-root", required=True, help="Directory containing workload outputs.")
    discover_p.add_argument("--output", default="", help="Write discovery JSON to this path (default: stdout).")
    discover_p.set_defaults(func=_cmd_discover)

    normalize_p = sub.add_parser(
        "normalize",
        help="Write comparative_samples.csv and the metrics manifest.",
    )
    normalize_p.add_argument(
        "--inputs-root",
        default="",
        help="Directory containing workload outputs (used for discovery and relative artifact paths).",
    )
    normalize_p.add_argument(
        "--manifest",
        default="",
        help="Comparative manifest whose timed samples define one row each.",
    )
    normalize_p.add_argument(
        "--csv",
        default="comparative_samples.csv",
        help="Output path for comparative_samples.csv.",
    )
    normalize_p.add_argument(
        "--manifest-out",
        default="metrics_manifest.json",
        help="Output path for the metrics manifest with missing_metrics.",
    )
    normalize_p.set_defaults(func=_cmd_normalize)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
