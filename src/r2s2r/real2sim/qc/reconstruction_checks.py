"""Shared decisions for the native workcell and its offline receipt reader."""

import math
import re
import sys

LOCAL_SPEC = "r2s2r.reconstruction.local/v2"
LEGACY_LOCAL_SPEC = "r2s2r.reconstruction.local/v1"
WORKCELL_HZ = 120
ANGULAR_HZ = 480
LEVER_ARM_M = 0.04
PROBE_RADIUS_M = 0.015
RIM_CLEARANCE_M = 0.005
ENCLOSURE_TOLERANCE_M = 0.001
PROBE_MASS_G = 20
BASE_TRIALS = (("placement", 0), ("tilted_drop", 0))
PROBE_TRIALS = (("containment", 0), ("containment", 0.18))


def _number(value, field):
    if type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max:
        raise ValueError(f"Expected a finite measurement for {field}")
    return value


def _vector(row, field):
    values = row.get(field)
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"Expected a 3-vector for {field}")
    return [_number(x, field) for x in values]


def _under(path, root):
    return path == root or (
        path.startswith(root + "/")
        and all(part not in ("", ".", "..") for part in path.split("/")[2:])
    )


def _contact_checks(row):
    supports = row.get("support_colliders")
    pairs = row.get("contacts")
    if (
        not isinstance(supports, list)
        or not supports
        or not all(isinstance(p, str) and _under(p, "/Workcell") for p in supports)
    ):
        raise ValueError("Missing or invalid support_colliders")
    if not isinstance(pairs, list):
        raise ValueError("Missing workcell contacts")
    table = probe = False
    for pair in pairs:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(p, str) and p.startswith("/") for p in pair)
        ):
            raise ValueError("Expected a pair of collider paths in contacts")
        for target, other in (pair, pair[::-1]):
            if _under(target, "/Target"):
                table |= other in supports
                probe |= other == "/Probe"
    return table, probe


def trial_checks(row: dict, *, legacy: bool = False) -> dict[str, bool]:
    """Evaluate placement, drop or containment from the measurements, never the verdict."""
    kind = row.get("trial")
    table, probe = _contact_checks(row)

    def metric(key):
        return _number(row.get(key), key)

    duration = 12 if kind == "containment" else 4
    end = metric("end_gap_mm")
    if metric("duration_s") != duration or metric("min_gap_mm") > end:
        raise ValueError(f"Inconsistent duration or minimum gap for {kind}")
    # v1 retained the end gap and a tail verdict, but not the maximum over the last 60 steps.
    peak = (
        abs(end) if legacy and "tail_max_abs_gap_mm" not in row else metric("tail_max_abs_gap_mm")
    )
    tilt = metric("final_tilt_deg")
    checks = {
        "table_contact": table,
        "correct_spawn": abs(
            metric("start_support_gap_mm") - (120 if kind == "tilted_drop" else 0.5)
        )
        <= 0.1,
        "tail_drift": 0 <= metric("tail_drift_mm") <= 1,
        "tail_rotation": 0 <= metric("tail_rotation_deg") <= 1,
        "tail_gap": abs(end) <= peak <= 2,
        "rest_upright": 0 <= tilt <= (180 if kind == "tilted_drop" else 5),
    }
    if kind == "containment":
        _vector(row, "probe_final_center_local_mm")
        if row.get("min_reported_probe_table_separation_mm") is not None:
            metric("min_reported_probe_table_separation_mm")
        drift4 = metric("probe_tail_drift_at_4s_mm")
        if (
            metric("probe_diameter_mm") != 2000 * PROBE_RADIUS_M
            or metric("probe_mass_g") != PROBE_MASS_G
            or drift4 < 0
            or row.get("probe_settled_at_4s") is not (drift4 <= 1)
        ):
            raise ValueError("Inconsistent containment probe or four-second measurement")
        checks.update(
            probe_hit_item=probe,
            probe_clear_of_table=metric("min_geometric_probe_table_clearance_mm") > 0.25,
            sphere_fully_inside=metric("probe_min_enclosure_margin_mm")
            >= -1000 * ENCLOSURE_TOLERANCE_M,
            clearance_below_rim=metric("probe_min_rim_clearance_mm") >= 1000 * RIM_CLEARANCE_M,
            probe_settled=0 <= metric("probe_tail_drift_at_12s_mm") <= 1,
        )
    return checks


def angular_error(row: dict) -> float:
    """Relative error of the measured angular velocity vector."""
    expected = _vector(row, "expected_rad_s")
    observed = _vector(row, "observed_rad_s")
    norm = math.hypot(*expected)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid expected angular velocity")
    return math.dist(observed, expected) / norm


def angular_passed(row: dict) -> bool:
    """Require both the recorded and independently computed errors to meet the limits."""
    error = _number(row.get("angular_error_fraction"), "angular_error_fraction")
    displacement = _number(row.get("com_displacement_error_um"), "com_displacement_error_um")
    measured = angular_error(row)
    return (
        0 <= error < 0.02
        and measured < 0.02
        and math.isclose(error, measured, abs_tol=1e-12)
        and 0 <= displacement < 2
    )


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def probe_fit(span_mm: list[float]) -> dict:
    """Report the minimum outer spans needed to enclose the sphere below the rim."""
    diameter = 2000 * PROBE_RADIUS_M
    tolerance = 1000 * ENCLOSURE_TOLERANCE_M
    rim = 1000 * RIM_CLEARANCE_M
    minimum = [diameter - 2 * tolerance] * 2 + [diameter + rim - tolerance]
    return {
        "probe_diameter_mm": diameter,
        "required_rim_clearance_mm": rim,
        "enclosure_tolerance_mm": tolerance,
        "outer_span_mm": span_mm,
        "minimum_span_mm": minimum,
        "insufficient_axes": [
            axis
            for axis, value, need in zip("xyz", span_mm, minimum, strict=True)
            if value < need - 1e-9
        ],
    }


def validate_local(receipt: dict) -> None:
    """Reject incomplete or inconsistent workcell evidence before accepting a shipment."""
    legacy = receipt.get("spec") == LEGACY_LOCAL_SPEC
    if not legacy and receipt.get("spec") != LOCAL_SPEC:
        raise ValueError("Unsupported local physics receipt")
    scene = receipt.get("scene_files")
    if (
        receipt.get("status") != "PASS"
        or not _sha256(receipt.get("workcell_sha256"))
        or not isinstance(scene, dict)
        or not scene
        or not all(name and _sha256(value) for name, value in scene.items())
        or receipt.get("workcell_hz") != WORKCELL_HZ
        or receipt.get("angular_hz") != ANGULAR_HZ
        or receipt.get("lever_arm_m") != LEVER_ARM_M
    ):
        raise ValueError("Invalid local workcell evidence, timing or lever arm")

    container = "containment_probe_fit" in receipt
    if (not legacy or "container" in receipt) and receipt.get("container") is not container:
        raise ValueError("Inconsistent containment trial declaration")
    if container:
        if legacy:
            raise ValueError(
                "Rerun station local --container to record enclosure and rim clearances"
            )
        fit = receipt["containment_probe_fit"]
        if (
            not isinstance(fit, dict)
            or fit.get("insufficient_axes") != []
            or fit != probe_fit(_vector(fit, "outer_span_mm"))
        ):
            raise ValueError("Missing or failed containment probe fit")
    trials = receipt.get("trials")
    expected = BASE_TRIALS + (PROBE_TRIALS if container else ())
    if not isinstance(trials, list) or len(trials) != len(expected):
        raise ValueError("Incomplete or duplicate workcell trials")
    for row, (kind, offset) in zip(trials, expected, strict=True):
        if not isinstance(row, dict) or row.get("trial") != kind:
            raise ValueError(f"Expected a {kind} trial")
        if (
            kind == "containment"
            and _number(row.get("probe_start_offset_fraction"), "probe_start_offset_fraction")
            != offset
        ):
            raise ValueError("Wrong containment probe offset")
        measured = trial_checks(row, legacy=legacy)
        declared = row.get("checks")
        if not isinstance(declared, dict) or declared.keys() != measured.keys():
            raise ValueError(f"Incomplete {kind} checks")
        for key, passed in measured.items():
            if not passed or declared[key] is not True:
                raise ValueError(f"Failed or inconsistent {kind} check: {key}")
        if (
            row.get("passed") is not True
            or row["support_colliders"] != trials[0]["support_colliders"]
        ):
            raise ValueError(f"Failed {kind} trial or inconsistent support colliders")

    angular = receipt.get("angular_response")
    if not isinstance(angular, list) or len(angular) != 3:
        raise ValueError("Expected three angular responses")
    for axis, row in zip("xyz", angular, strict=True):
        if (
            not isinstance(row, dict)
            or row.get("axis") != axis
            or row.get("passed") is not True
            or not angular_passed(row)
        ):
            raise ValueError(f"Missing or failed angular response on {axis}")
