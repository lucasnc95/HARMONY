#!/usr/bin/env python3
"""Deterministic Hockney network projection model for HARMONY Pre-Cluster Validation.

Issue #39 (P3). Reads ``comparative_samples.csv`` + ``colab/cluster_profiles.json`` and emits
``network_projections.csv`` -- one row per ``(sample_id, profile_name)``, modeled fields only.

The model is pure post-measurement (Mode A): it never mutates measured samples, never adds columns to
``comparative_samples.csv``, and never invents measured values. Every network value it emits is
*modeled* and labeled as such, strictly separated from ``measured_real`` values (which it only
carries through, unchanged, for reference).

Core formula (deterministic, no jitter)::

    t_hockney(B, M, profile) = latency_s * M + B / bandwidth_Bps
    latency_s        = latency_us * 1e-6
    bandwidth_Bps    = bandwidth_GBps * 1e9

Variation is represented only as declared nominal/pessimistic profile variants; there is no
``jitter_pct * k`` term.

B / M semantics (explicit):
  * per-rank critical path by default;
  * if only global totals exist, convert with documented ``P_comm``
    (B = B_global / P_comm, M = M_global / P_comm) and mark ``comm_scope=global_estimated``;
  * if unknown, do not invent: set ``bytes_unknown/messages_unknown=true`` and emit parametric
    sensitivity only, marked ``modeled_parametric``.

Traffic separation (when exposed):
  * ``B_halo_fixed / M_halo_fixed`` -- algorithmic halo/exchange traffic;
  * ``B_rebalance = bytes_moved_total / M_rebalance`` -- rebalancing traffic.

No double-counting:
  * reference profile is ``loopback_reference`` unless filled by a same-session MPI ping-pong
    measurement (then ``loopback_measured``); ``t_hockney_reference = t_hockney(..., reference)``.
  * ``loopback_reference`` increment is 0.
  * if ``comm_measured_local_s`` is available:
      ``t_projected_s = wall_real_s - comm_measured_local_s + t_comm_modeled_s(profile)``
    else (incremental, no overlap model):
      ``t_projected_incremental_s = max(0, t_comm_modeled_s(profile) - t_hockney_reference)``,
      labeled ``projection_kind=incremental_no_overlap_model``, with ``wall_real_s`` preserved intact.
  * ``t_delta_raw_s`` (signed) and/or ``clamped_to_zero=true`` are recorded on clamp.

``asymmetry_ratio``: informational-only in v1 (does NOT multiply ``t_hockney``). Documented here and
in ``colab/cluster_profiles.json``.

Every row carries a ``feedback_bias_note`` (Mode A: balancing decisions reacted to real loopback /
shared-L4 contention, not to the simulated profile; projections are conditional sensitivity, not
counterfactual balancer decisions).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

COLAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = COLAB_DIR.parent

SCHEMA_VERSION = "1.0"
PROJECTIONS_NAME = "network_projections.csv"
DEFAULT_PROFILES_NAME = "cluster_profiles.json"
DEFAULT_REFERENCE_PROFILE = "loopback_reference"

# Hockney unit conversions.
US_PER_S = 1e6
GBPS_TO_BPS = 1e9

# v1 contract: asymmetry_ratio is informational-only and does NOT scale t_hockney.
ASYMMETRY_RATIO_MULTIPLIES_HOCKNEY = False

FEEDBACK_BIAS_NOTE = (
    "Mode A feedback bias: adaptive/dynamic_threshold made migration decisions reacting to real "
    "loopback / shared-L4 contention, not to the simulated profile latency. Projections are "
    "conditional sensitivity ('given observed decisions'), not counterfactual balancer behavior."
)

NA = ""  # missing / not-applicable marker for modeled output cells


# ---------------------------------------------------------------------------
# Profile loading
# ---------------------------------------------------------------------------
def load_profiles(profiles_path: str | os.PathLike[str]) -> List[Dict[str, Any]]:
    """Load cluster profiles from JSON.

    Returns a list of profile dicts, each carrying at least
    ``name, latency_us, bandwidth_GBps, asymmetry_ratio, variant, notes``.
    """
    path = Path(profiles_path)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level JSON must be an object with a 'profiles' array")
    profiles = data.get("profiles")
    if not isinstance(profiles, list):
        raise ValueError(f"{path}: 'profiles' must be a list")
    for p in profiles:
        if not isinstance(p, dict):
            raise ValueError(f"{path}: each profile must be an object")
        for key in ("name", "latency_us", "bandwidth_GBps", "asymmetry_ratio", "variant", "notes"):
            if key not in p:
                raise ValueError(f"{path}: profile {p.get('name')} missing required field '{key}'")
    return profiles


def find_profile(profiles: Sequence[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    for p in profiles:
        if p.get("name") == name:
            return p
    return None


# ---------------------------------------------------------------------------
# Hockney formula (deterministic)
# ---------------------------------------------------------------------------
def t_hockney(b: float, m: float, profile: Dict[str, Any]) -> float:
    """Deterministic Hockney time in seconds.

    ``t = latency_s * M + B / bandwidth_Bps`` with
    ``latency_s = latency_us * 1e-6`` and ``bandwidth_Bps = bandwidth_GBps * 1e9``.

    ``asymmetry_ratio`` is NOT applied (informational-only in v1).
    """
    latency_s = float(profile["latency_us"]) / US_PER_S
    bandwidth_bps = float(profile["bandwidth_GBps"]) * GBPS_TO_BPS
    if bandwidth_bps <= 0:
        raise ValueError(f"profile {profile.get('name')} has non-positive bandwidth_GBps")
    return latency_s * float(m) + float(b) / bandwidth_bps


# ---------------------------------------------------------------------------
# Defensive cell readers (input schema is not frozen here; accept aliases)
# ---------------------------------------------------------------------------
def _get(row: Dict[str, Any], *names: str, default: Any = NA) -> Any:
    for n in names:
        if n in row and row[n] is not None and str(row[n]).strip() != "":
            return row[n]
    return default


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool(value: Any) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y", "t")


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return NA
    if math.isnan(value) or math.isinf(value):
        return NA
    return repr(round(value, 9))


# ---------------------------------------------------------------------------
# B / M scope resolution
# ---------------------------------------------------------------------------
def resolve_b_m(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the per-rank bytes/messages used by Hockney and the comm scope.

    Never invents values: when B/M cannot be determined, returns
    ``bytes_unknown=messages_unknown=True`` and ``modeled_parametric=True``.
    """
    bytes_unknown = _to_bool(_get(sample, "bytes_unknown"))
    messages_unknown = _to_bool(_get(sample, "messages_unknown"))

    b_global = _to_float(_get(sample, "B_global", "bytes_total", "b_global"))
    m_global = _to_float(_get(sample, "M_global", "messages_total", "m_global"))
    p_comm = _to_float(_get(sample, "P_comm", "comm_ranks", "comm_p", "ranks"))

    b_per_rank = _to_float(_get(sample, "bytes_per_rank", "B_per_rank", "B"))
    m_per_rank = _to_float(_get(sample, "messages_per_rank", "M_per_rank", "M"))

    b_halo = _to_float(_get(sample, "B_halo_fixed", "halo_bytes", "b_halo_fixed"))
    m_halo = _to_float(_get(sample, "M_halo_fixed", "halo_messages", "m_halo_fixed"))
    b_rebalance = _to_float(_get(sample, "bytes_moved_total", "bytes_moved", "b_rebalance"))
    m_rebalance = _to_float(_get(sample, "M_rebalance", "rebalance_messages", "m_rebalance"))

    out: Dict[str, Any] = {
        "B_used": NA,
        "M_used": NA,
        "comm_scope": "unknown",
        "bytes_unknown": "false",
        "messages_unknown": "false",
        "modeled_parametric": "false",
        "b_m_assumption": NA,
        "B_halo_fixed": _fmt(b_halo),
        "M_halo_fixed": _fmt(m_halo),
        "B_rebalance": _fmt(b_rebalance),
        "M_rebalance": _fmt(m_rebalance),
    }

    # Explicit unknown flags win: do not invent.
    if bytes_unknown or messages_unknown:
        out["comm_scope"] = "unknown"
        out["bytes_unknown"] = "true"
        out["messages_unknown"] = "true"
        out["modeled_parametric"] = "true"
        out["b_m_assumption"] = "B/M unknown; no conversion applied; parametric sensitivity only."
        return out

    # 1) Per-rank critical path (default).
    if b_per_rank is not None and m_per_rank is not None:
        out["B_used"] = _fmt(b_per_rank)
        out["M_used"] = _fmt(m_per_rank)
        out["comm_scope"] = "per_rank_critical_path"
        out["b_m_assumption"] = "per-rank critical-path bytes/messages used as-is."
        return out

    # 2) Derive total from exposed halo + rebalance components when per-rank/global absent.
    if b_halo is not None and m_halo is not None and b_rebalance is not None and m_rebalance is not None:
        out["B_used"] = _fmt(b_halo + b_rebalance)
        out["M_used"] = _fmt(m_halo + m_rebalance)
        out["comm_scope"] = "per_rank_critical_path"
        out["b_m_assumption"] = ("derived total = B_halo_fixed + B_rebalance, "
                                 "M_halo_fixed + M_rebalance (no global totals available).")
        return out

    # 3) Global totals converted with documented P_comm.
    if b_global is not None and m_global is not None and p_comm is not None and p_comm > 0:
        out["B_used"] = _fmt(b_global / p_comm)
        out["M_used"] = _fmt(m_global / p_comm)
        out["comm_scope"] = "global_estimated"
        out["bytes_unknown"] = "false"
        out["messages_unknown"] = "false"
        out["b_m_assumption"] = (
            f"B = B_global / P_comm = {b_global} / {p_comm}; "
            f"M = M_global / P_comm = {m_global} / {p_comm}."
        )
        return out

    # 4) Cannot determine: do not invent.
    out["comm_scope"] = "unknown"
    out["bytes_unknown"] = "true"
    out["messages_unknown"] = "true"
    out["modeled_parametric"] = "true"
    out["b_m_assumption"] = "B/M not available from measured sample; parametric sensitivity only."
    return out


def _parse_optional_float(row: Dict[str, Any], *names: str) -> Optional[float]:
    v = _get(row, *names)
    if v is NA:
        return None
    return _to_float(v)


# ---------------------------------------------------------------------------
# Per-sample projection
# ---------------------------------------------------------------------------
def project_sample(
    sample: Dict[str, Any],
    profile: Dict[str, Any],
    reference_profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Produce one modeled projection row for (sample, profile)."""
    bm = resolve_b_m(sample)
    b_used = _to_float(bm["B_used"]) if bm["B_used"] != NA else None
    m_used = _to_float(bm["M_used"]) if bm["M_used"] != NA else None

    sample_id = _get(sample, "sample_id", default=NA)
    wall_real_s = _to_float(_get(sample, "wall_real_s", "wall_time_s"))
    comm_measured_local_s = _parse_optional_float(sample, "comm_measured_local_s", "comm_measured_s", "comm_local_s")

    # Reference time (always computed against the reference profile).
    t_hockney_reference: Optional[float] = None
    if b_used is not None and m_used is not None:
        t_hockney_reference = t_hockney(b_used, m_used, reference_profile)

    t_comm_modeled: Optional[float] = None
    t_projected_s: Optional[float] = None
    t_projected_incremental_s: Optional[float] = None
    t_delta_raw_s: Optional[float] = None
    clamped_to_zero = False
    projection_kind = "incremental_no_overlap_model"
    notes: List[str] = []

    if wall_real_s is None:
        notes.append("wall_real_s missing from measured sample; projection uses incremental form only.")

    if comm_measured_local_s is not None and b_used is not None and m_used is not None:
        # Substitution of measured local comm by modeled comm (no double counting).
        t_comm_modeled = t_hockney(b_used, m_used, profile)
        if wall_real_s is not None:
            t_projected_s = wall_real_s - comm_measured_local_s + t_comm_modeled
            t_delta_raw_s = t_projected_s - wall_real_s
        projection_kind = "substitution_measured_local_comm"
        notes.append("comm_measured_local_s available: substituted measured local comm with modeled comm.")
    else:
        # Incremental, no compute-comm overlap model.
        if b_used is not None and m_used is not None:
            t_comm_modeled = t_hockney(b_used, m_used, profile)
            if t_hockney_reference is not None:
                t_delta_raw_s = t_comm_modeled - t_hockney_reference
                t_projected_incremental_s = max(0.0, t_delta_raw_s)
                if t_delta_raw_s < 0:
                    clamped_to_zero = True
                    notes.append("t_delta_raw_s < 0; clamped incremental projection to 0 (clamped_to_zero=true).")
                else:
                    notes.append("incremental projection (no overlap / no balancer-decision capture).")
        else:
            notes.append("B/M unknown: parametric sensitivity only; no numeric t_hockney computed.")

    # Reference-profile increment is 0 (incremental form) when B/M are known:
    # loopback_reference adds nothing beyond itself.
    if (
        profile.get("name") == reference_profile.get("name")
        and comm_measured_local_s is None
        and b_used is not None
        and m_used is not None
    ):
        if t_delta_raw_s is not None:
            t_delta_raw_s = 0.0 if t_delta_raw_s == 0.0 else t_delta_raw_s
        t_projected_incremental_s = 0.0 if (t_projected_incremental_s or 0.0) == 0.0 else t_projected_incremental_s
        clamped_to_zero = False
        notes.append("reference profile increment is 0 by construction.")

    # wall_real_s is preserved intact (measured_real), never mutated.
    wall_real_s_out = _fmt(wall_real_s)

    row: Dict[str, Any] = {
        "sample_id": sample_id,
        "profile_name": profile.get("name", NA),
        "variant": profile.get("variant", NA),
        "latency_us": _fmt(_to_float(profile.get("latency_us"))),
        "bandwidth_GBps": _fmt(_to_float(profile.get("bandwidth_GBps"))),
        "asymmetry_ratio": _fmt(_to_float(profile.get("asymmetry_ratio"))),
        "asymmetry_ratio_applies_to_hockney": str(ASYMMETRY_RATIO_MULTIPLIES_HOCKNEY).lower(),
        "comm_scope": bm["comm_scope"],
        "B_used": bm["B_used"],
        "M_used": bm["M_used"],
        "bytes_unknown": bm["bytes_unknown"],
        "messages_unknown": bm["messages_unknown"],
        "modeled_parametric": bm["modeled_parametric"],
        "t_hockney_s": _fmt(t_comm_modeled if t_comm_modeled is not None else (t_hockney(b_used, m_used, profile) if (b_used is not None and m_used is not None) else None)),
        "t_hockney_reference_s": _fmt(t_hockney_reference),
        "t_comm_modeled_s": _fmt(t_comm_modeled),
        "t_projected_s": _fmt(t_projected_s),
        "t_projected_incremental_s": _fmt(t_projected_incremental_s),
        "projection_kind": projection_kind,
        "t_delta_raw_s": _fmt(t_delta_raw_s),
        "clamped_to_zero": str(clamped_to_zero).lower(),
        "wall_real_s": wall_real_s_out,
        "comm_measured_local_s": _fmt(comm_measured_local_s),
        "B_halo_fixed": bm["B_halo_fixed"],
        "M_halo_fixed": bm["M_halo_fixed"],
        "B_rebalance": bm["B_rebalance"],
        "M_rebalance": bm["M_rebalance"],
        "b_m_assumption": bm["b_m_assumption"],
        "notes": " | ".join(notes) if notes else NA,
        "feedback_bias_note": FEEDBACK_BIAS_NOTE,
        "value_domain": "modeled",
    }
    return row


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
PROJECTION_COLUMNS: Tuple[str, ...] = (
    "sample_id",
    "profile_name",
    "variant",
    "latency_us",
    "bandwidth_GBps",
    "asymmetry_ratio",
    "asymmetry_ratio_applies_to_hockney",
    "comm_scope",
    "B_used",
    "M_used",
    "bytes_unknown",
    "messages_unknown",
    "modeled_parametric",
    "t_hockney_s",
    "t_hockney_reference_s",
    "t_comm_modeled_s",
    "t_projected_s",
    "t_projected_incremental_s",
    "projection_kind",
    "t_delta_raw_s",
    "clamped_to_zero",
    "wall_real_s",
    "comm_measured_local_s",
    "B_halo_fixed",
    "M_halo_fixed",
    "B_rebalance",
    "M_rebalance",
    "b_m_assumption",
    "notes",
    "feedback_bias_note",
    "value_domain",
)


def run(
    samples_path: str | os.PathLike[str],
    profiles_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    reference_profile_name: str = DEFAULT_REFERENCE_PROFILE,
) -> int:
    """Write ``network_projections.csv``. Returns process exit code (0 on success)."""
    samples_path = Path(samples_path)
    profiles_path = Path(profiles_path)
    output_path = Path(output_path)

    profiles = load_profiles(profiles_path)
    reference_profile = find_profile(profiles, reference_profile_name)
    if reference_profile is None:
        names = ", ".join(p.get("name", "?") for p in profiles) or "(none)"
        raise SystemExit(f"reference profile '{reference_profile_name}' not in {profiles_path} (profiles: {names})")

    with open(samples_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        samples = list(reader)

    out_rows: List[Dict[str, Any]] = []
    for sample in samples:
        for profile in profiles:
            out_rows.append(project_sample(sample, profile, reference_profile))

    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PROJECTION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="colab/network_model.py",
        description="Deterministic Hockney network projections (issue #39).",
    )
    parser.add_argument("--samples", required=True, help="Path to comparative_samples.csv")
    parser.add_argument("--profiles", required=True, help="Path to cluster_profiles.json")
    parser.add_argument("--output", required=True, help="Path to write network_projections.csv")
    parser.add_argument(
        "--reference-profile",
        default=DEFAULT_REFERENCE_PROFILE,
        help=f"Reference profile name (default: {DEFAULT_REFERENCE_PROFILE}). "
        "Use 'loopback_measured' only when filled by same-session MPI ping-pong.",
    )
    args = parser.parse_args(argv)
    try:
        return run(args.samples, args.profiles, args.output, args.reference_profile)
    except (SystemExit,):
        raise
    except Exception as exc:  # pragma: no cover - CLI error surface
        print(f"network_model.py: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
