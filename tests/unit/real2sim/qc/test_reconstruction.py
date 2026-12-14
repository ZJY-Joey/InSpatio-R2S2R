"""Acceptance of local physics receipts, without loading USD or running Isaac."""

import json
from hashlib import sha256

import pytest

from r2s2r.real2sim.assembly import reconstruction as authoring
from r2s2r.real2sim.assembly.reconstruction_order import content_digest
from r2s2r.real2sim.qc import reconstruction, reconstruction_checks

pytestmark = pytest.mark.fast
MODEL = "a" * 64
GLB = "b" * 64


def _trial(kind):
    return {
        "trial": kind,
        "duration_s": 4,
        "start_support_gap_mm": 120 if kind == "tilted_drop" else 0.5,
        "tail_drift_mm": 0.25,
        "tail_rotation_deg": 0.1,
        "final_tilt_deg": 0.1,
        "end_gap_mm": -0.01,
        "min_gap_mm": -0.1,
        "support_colliders": ["/Workcell/table"],
        "contacts": [["/Target/Collider", "/Workcell/table"]],
        "checks": dict.fromkeys(
            (
                "table_contact",
                "correct_spawn",
                "tail_drift",
                "tail_rotation",
                "tail_gap",
                "rest_upright",
            ),
            True,
        ),
        "passed": True,
    }


@pytest.fixture
def receipt():
    return {
        "spec": "r2s2r.reconstruction.local/v1",
        "status": "PASS",
        "asset_id": "carton",
        "usd_sha256": MODEL,
        "input_files": {"model.usdc": MODEL},
        "workcell_sha256": "c" * 64,
        "scene_files": {"table.usda": "d" * 64},
        "workcell_hz": 120,
        "angular_hz": 480,
        "lever_arm_m": 0.04,
        "trials": [_trial("placement"), _trial("tilted_drop")],
        "angular_response": [
            {
                "axis": axis,
                "expected_rad_s": [int(axis == a) for a in "xyz"],
                "observed_rad_s": [0.99 if axis == a else 0 for a in "xyz"],
                "angular_error_fraction": 0.01,
                "com_displacement_error_um": 0.1,
                "passed": True,
            }
            for axis in "xyz"
        ],
    }


@pytest.fixture
def submit(tmp_path, monkeypatch):
    # Only the unrelated material, USD and image checks are stubbed.
    def write(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    material = {"asset_id": "carton", "model_sha256": GLB, "record_sha256": "e" * 64}
    monkeypatch.setattr(authoring, "material_record", lambda job: material)
    monkeypatch.setattr(reconstruction, "input_files", lambda path: {path.name: MODEL})
    monkeypatch.setattr(reconstruction, "collider_budget", lambda path: {"count": 1, "limit": 20})
    monkeypatch.setattr(reconstruction, "_check_frames", lambda capture, folder: None)
    usd = tmp_path / "model.usdc"
    usd.touch()
    capture = write(
        "views.json",
        {
            "spec": "r2s2r.reconstruction.appearance/v1",
            "status": "PASS",
            "asset_id": "carton",
            "usd_sha256": MODEL,
            "input_files": {usd.name: MODEL},
            "glb_sha256": GLB,
        },
    )
    review = write(
        "review.json",
        {
            "asset_id": "carton",
            "appearance_sha256": sha256(capture.read_bytes()).hexdigest(),
            "decision": "approved",
            "reviewer": "test fixture",
            "reference": "fixture",
        },
    )
    return lambda data: reconstruction.submit(
        tmp_path, usd, write("local.json", data), capture, review
    )


def test_original_local_receipt_is_accepted_and_repeatable(submit, receipt):
    result = submit(receipt)
    assert result["status"] == "PASS"
    assert submit(receipt) == result


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("glass_ior", 1),
        ("glass_ior", float("nan")),
        ("glass_color", [0.1, 2, 0.3]),
        ("depth", 0),
        ("thin_walled", 0),
        ("frosting_roughness", float("inf")),
        ("preview_opacity", True),
        ("unrecognised", 0.1),
    ],
)
def test_glass_brief_rejects_invalid_inputs(key, invalid):
    values = {
        "glass_ior": 1.5,
        "depth": 0.03,
        "glass_color": [0.9, 0.95, 1],
        "thin_walled": False,
        "frosting_roughness": 0.06,
        "preview_opacity": 0.25,
    }
    authoring.check_glass_parts({"/Bottle/Shell": values})
    with pytest.raises(ValueError, match="glass"):
        authoring.check_glass_parts({"/Bottle/Shell": {**values, key: invalid}})


def test_submit_checks_frozen_optics_before_acceptance(submit, receipt, monkeypatch, tmp_path):
    original = authoring.material_record
    parts = {"/Bottle/Body": {}}
    monkeypatch.setattr(
        authoring, "material_record", lambda job: {**original(job), "glass_parts": parts}
    )

    def reject(usd, expected):
        assert expected == parts
        raise ValueError("Missing bound glass on /Bottle/Body")

    monkeypatch.setattr(reconstruction.glass, "verify_file", reject)
    with pytest.raises(ValueError, match="/Bottle/Body"):
        submit(receipt)
    assert not (tmp_path / "submission.json").exists()


@pytest.mark.parametrize("case", ["missing_contact", "outside_threshold", "missing_measurements"])
def test_invalid_physics_never_creates_a_submission(tmp_path, submit, receipt, case):
    trial = receipt["trials"][0]
    if case == "missing_contact":
        del trial["checks"]["table_contact"]
        trial["contacts"] = []
    elif case == "outside_threshold":
        trial["tail_drift_mm"] = 10
        receipt["angular_response"][0]["angular_error_fraction"] = 0.5
    else:
        for key in ("workcell_sha256", "scene_files", "workcell_hz", "angular_hz", "lever_arm_m"):
            del receipt[key]
        receipt["trials"] = [
            {"trial": row["trial"], "passed": True, "checks": {"correct_spawn": True}}
            for row in receipt["trials"]
        ]
        receipt["angular_response"] = [{"axis": a, "passed": True} for a in "xyz"]
    with pytest.raises(ValueError):
        submit(receipt)
    assert not (tmp_path / "submission.json").exists()
    assert not (tmp_path / "local-evidence.json").exists()


@pytest.fixture
def current(receipt):
    receipt.update(spec="r2s2r.reconstruction.local/v2", container=False)
    for row in receipt["trials"]:
        row["tail_max_abs_gap_mm"] = 0.05
    return receipt


def test_limits_and_reversed_root_contacts(submit, current):
    for row in current["trials"]:
        row.update(
            support_colliders=["/Workcell"],
            contacts=[["/Workcell", "/Target"]],
            tail_drift_mm=1,
            tail_rotation_deg=1,
            tail_max_abs_gap_mm=2,
            final_tilt_deg=90 if row["trial"] == "tilted_drop" else 5,
        )
    assert submit(current)["status"] == "PASS"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("duration_s", 1),
        ("contacts", []),
        ("contacts", [["/TargetOther", "/Workcell/table"]]),
        ("contacts", [["/Target", "/Workcell/wall"], ["/Probe", "/Workcell/table"]]),
        ("contacts", [["/Target"]]),
        ("support_colliders", []),
        ("start_support_gap_mm", 0.8),
        ("tail_drift_mm", 1.01),
        ("tail_drift_mm", -1),
        ("tail_rotation_deg", 1.01),
        ("tail_max_abs_gap_mm", 2.01),
        ("tail_max_abs_gap_mm", 0),
        ("end_gap_mm", float("nan")),
        ("min_gap_mm", float("-inf")),
        ("final_tilt_deg", 5.01),
        ("tail_drift_mm", True),
        ("passed", 1),
        ("checks", {"correct_spawn": True}),
    ],
)
def test_placement_cannot_rely_on_pass_flags(submit, current, field, value):
    current["trials"][0][field] = value
    with pytest.raises(ValueError):
        submit(current)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("axis", "y"),
        ("expected_rad_s", [0, 0, 0]),
        ("observed_rad_s", [1, 0]),
        ("observed_rad_s", [0.5, 0, 0]),
        ("observed_rad_s", [float("nan"), 0, 0]),
        ("angular_error_fraction", 0.009),  # In bounds but inconsistent with the vectors.
        ("angular_error_fraction", 0.02),
        ("angular_error_fraction", float("inf")),
        ("com_displacement_error_um", 2),
        ("com_displacement_error_um", -1),
        ("passed", False),
    ],
)
def test_angular_response_is_recomputed(submit, current, field, value):
    current["angular_response"][0][field] = value
    with pytest.raises(ValueError):
        submit(current)


@pytest.mark.parametrize(
    "case", ["header", "source", "rate", "duplicate", "extra", "axis", "peak", "checks", "drop"]
)
def test_incomplete_or_misidentified_trials(submit, current, case):
    trials = current["trials"]
    if case == "header":
        del current["workcell_sha256"]
    elif case == "source":
        current["scene_files"]["table.usda"] = "invalid"
    elif case == "rate":
        current["angular_hz"] = 120
    elif case == "duplicate":
        trials[1] = trials[0]
    elif case == "extra":
        trials.append(trials[1])
    elif case == "axis":
        current["angular_response"].pop()
    elif case == "peak":
        del trials[0]["tail_max_abs_gap_mm"]
    elif case == "checks":
        trials[0]["checks"]["table_contact"] = 1
    elif case == "drop":
        trials[1]["start_support_gap_mm"] = 0.5
    with pytest.raises(ValueError):
        submit(current)


@pytest.fixture
def container(current):
    current.update(
        container=True, containment_probe_fit=reconstruction_checks.probe_fit([80, 60, 90])
    )
    for offset in (0, 0.18):
        probe = _trial("containment")
        probe.update(
            duration_s=12,
            tail_max_abs_gap_mm=0.1,
            probe_start_offset_fraction=offset,
            probe_diameter_mm=30,
            probe_mass_g=20,
            probe_final_center_local_mm=[0, 0, 20],
            min_reported_probe_table_separation_mm=None,
            min_geometric_probe_table_clearance_mm=1,
            probe_min_enclosure_margin_mm=0,
            probe_min_rim_clearance_mm=5,
            probe_tail_drift_at_4s_mm=2,
            probe_settled_at_4s=False,
            probe_tail_drift_at_12s_mm=1,
        )
        probe["contacts"].append(["/Probe", "/Target/Collider"])
        probe["checks"].update(
            probe_hit_item=True,
            probe_clear_of_table=True,
            sphere_fully_inside=True,
            clearance_below_rim=True,
            probe_settled=True,
        )
        current["trials"].append(probe)
    return current


def test_settling_at_four_seconds_is_only_diagnostic(submit, container):
    assert submit(container)["status"] == "PASS"


def test_legacy_containment_needs_new_trials(submit, container):
    container["spec"] = "r2s2r.reconstruction.local/v1"
    del container["container"]
    for row in container["trials"]:
        del row["tail_max_abs_gap_mm"]
    for row in container["trials"][2:]:
        del row["probe_min_rim_clearance_mm"], row["probe_min_enclosure_margin_mm"]
    with pytest.raises(ValueError, match="station local --container"):
        submit(container)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("probe_start_offset_fraction", 0),
        ("probe_min_enclosure_margin_mm", -1.01),
        ("probe_min_rim_clearance_mm", 4.99),
        ("probe_tail_drift_at_12s_mm", 1.1),
        ("min_geometric_probe_table_clearance_mm", 0.25),
        ("contacts", [["/Target", "/Workcell/table"]]),
    ],
)
def test_both_container_trials_need_measured_clearances(submit, container, field, value):
    container["trials"][3][field] = value
    with pytest.raises(ValueError):
        submit(container)


def test_cannot_omit_the_probe_trials_or_claim_an_impossible_fit(submit, container):
    container["containment_probe_fit"]["outer_span_mm"][2] = 10
    with pytest.raises(ValueError, match="fit"):
        submit(container)
    container.pop("containment_probe_fit")
    del container["trials"][2:]
    with pytest.raises(ValueError, match="containment"):
        submit(container)


def test_delivery_revalidates_the_bound_measurements(tmp_path, submit, current, monkeypatch):
    result = submit(current)
    evidence = tmp_path / "local-evidence.json"
    usd = tmp_path / "model.usdc"

    def deliver():
        return reconstruction.deliver_approved(tmp_path, usd, tmp_path / "shipment")

    monkeypatch.setattr(reconstruction, "publish", lambda *args, **kwargs: kwargs)
    assert deliver()["expected_files"] == {usd.name: MODEL}
    evidence.unlink()  # A previous version stored only the digest.
    with pytest.raises(ValueError, match="Missing local evidence"):
        deliver()
    original = json.dumps(result, sort_keys=True)
    (tmp_path / "submission.json").write_text(original, encoding="utf-8")
    assert submit(current) == result
    assert (tmp_path / "submission.json").read_text(encoding="utf-8") == original
    assert deliver()["expected_files"] == {usd.name: MODEL}

    current["trials"][1]["tail_drift_mm"] = 5
    evidence.write_text(json.dumps(current), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        deliver()
    # Even an internally consistent pre-fix submission needs its measurements checked.
    result["evidence_sha256"]["local"] = sha256(evidence.read_bytes()).hexdigest()
    del result["content_sha256"]
    result["content_sha256"] = content_digest(result)
    (tmp_path / "submission.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="tail_drift"):
        deliver()
    assert not (tmp_path / "shipment").exists()
