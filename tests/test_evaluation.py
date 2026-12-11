from __future__ import annotations

from tests.conftest import login_client


def test_evaluation_summary_and_export_reports():
    client, csrf = login_client("res_one", "ResOne#Pass123")
    r_exp = client.post(
        "/api/experiments",
        headers={"X-CSRF-Token": csrf},
        json={"stage": "RUNTIME", "fault_type": "stale_output", "severity": 0.5, "seed": 9},
    )
    assert r_exp.status_code == 201
    exp_id = r_exp.json()["experiment_id"]

    r_sum = client.get("/api/evaluation/summary")
    assert r_sum.status_code == 200
    assert r_sum.json()["evaluated"] is True

    r_csv = client.get(f"/api/experiments/{exp_id}/export?fmt=csv")
    assert r_csv.status_code == 200
    assert "experiment_code" in r_csv.text

    r_json = client.get(f"/api/experiments/{exp_id}/export?fmt=json")
    assert r_json.status_code == 200
    assert "runs" in r_json.json()


def test_system_theme_and_profile_update():
    client, csrf = login_client("res_one", "ResOne#Pass123")
    r_theme = client.post("/auth/theme", headers={"X-CSRF-Token": csrf}, json={"theme": "system"})
    assert r_theme.status_code == 200
    assert r_theme.json()["theme"] == "system"

    r_prof = client.post(
        "/auth/profile",
        headers={"X-CSRF-Token": csrf},
        json={"full_name": "Researcher One", "title_role": "Edge AI Lead", "organization": "CIH Lab", "phone_number": "+919876543210", "bio": "Studying L0-L3 identifiability."},
    )
    assert r_prof.status_code == 200
    assert r_prof.json()["updated"] is True
