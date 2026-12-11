from __future__ import annotations

from tests.conftest import login_client


def test_blind_diagnosis_and_abstention_on_l0():
    client, csrf = login_client("res_one", "ResOne#Pass123")
    r_exp = client.post(
        "/api/experiments",
        headers={"X-CSRF-Token": csrf},
        json={"stage": "SENSOR", "fault_type": "channel_zero", "severity": 1.0, "seed": 42},
    )
    assert r_exp.status_code == 201
    run_id = r_exp.json()["faulty_run_id"]

    # At L0, instrumentation-aware engine must abstain due to insufficient evidence
    d_l0 = client.post(
        f"/api/runs/{run_id}/diagnose",
        headers={"X-CSRF-Token": csrf},
        json={"method": "INSTRUMENTATION_AWARE", "observability_level": "L0"},
    )
    assert d_l0.status_code == 200
    assert d_l0.json()["abstained"] is True
    assert d_l0.json()["status"] == "INSUFFICIENT_EVIDENCE"

    # At L3, it identifies SENSOR
    d_l3 = client.post(
        f"/api/runs/{run_id}/diagnose",
        headers={"X-CSRF-Token": csrf},
        json={"method": "INSTRUMENTATION_AWARE", "observability_level": "L3"},
    )
    assert d_l3.status_code == 200
    assert d_l3.json()["predicted_stage"] == "SENSOR"

    # Random forest & Rule-based baselines also run cleanly
    d_rf = client.post(
        f"/api/runs/{run_id}/diagnose",
        headers={"X-CSRF-Token": csrf},
        json={"method": "RANDOM_FOREST", "observability_level": "L3"},
    )
    assert d_rf.status_code == 200 and len(d_rf.json()["ranked_causes"]) == 4
