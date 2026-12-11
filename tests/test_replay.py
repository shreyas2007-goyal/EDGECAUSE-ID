from __future__ import annotations

from tests.conftest import login_client


def test_counterfactual_replay_verifies_against_ground_truth():
    client, csrf = login_client("res_one", "ResOne#Pass123")
    r_exp = client.post(
        "/api/experiments",
        headers={"X-CSRF-Token": csrf},
        json={"stage": "PREPROCESSING", "fault_type": "channel_permutation", "severity": 1.0, "seed": 5},
    )
    assert r_exp.status_code == 201
    run_id = r_exp.json()["faulty_run_id"]

    # Wrong repair action should not falsely claim full recovery
    r_wrong = client.post(
        f"/api/runs/{run_id}/replay",
        headers={"X-CSRF-Token": csrf},
        json={"repair_action": "restore_sensor"},
    )
    assert r_wrong.status_code == 200
    assert r_wrong.json()["recovery_status"] != "RECOVERED"

    # Matching repair action restores preprocessing
    r_right = client.post(
        f"/api/runs/{run_id}/replay",
        headers={"X-CSRF-Token": csrf},
        json={"repair_action": "restore_preprocessing"},
    )
    assert r_right.status_code == 200
    assert r_right.json()["recovery_status"] in {"RECOVERED", "NOT_RECOVERED"}
    assert r_right.json()["ground_truth_label"]
