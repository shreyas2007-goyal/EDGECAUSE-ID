from __future__ import annotations

from tests.conftest import login_client


def test_viewer_cannot_mutate_or_inject_faults():
    v_client, v_csrf = login_client("viewer_test", "Viewer#Pass123")
    assert v_client.get("/api/datasets").status_code == 200
    assert v_client.post("/api/datasets/import", headers={"X-CSRF-Token": v_csrf}).status_code == 403
    assert v_client.post("/api/experiments", headers={"X-CSRF-Token": v_csrf}, json={}).status_code == 403
    assert v_client.get("/api/admin/users").status_code == 403


def test_researcher_cannot_access_admin_or_other_users_experiments():
    r1_client, r1_csrf = login_client("res_one", "ResOne#Pass123")
    r2_client, _ = login_client("res_two", "ResTwo#Pass123")

    assert r1_client.get("/api/admin/users").status_code == 403

    r_exp = r1_client.post(
        "/api/experiments",
        headers={"X-CSRF-Token": r1_csrf},
        json={"stage": "SENSOR", "fault_type": "gaussian_noise", "severity": 0.4, "seed": 11},
    )
    assert r_exp.status_code == 201
    exp_id = r_exp.json()["experiment_id"]

    # Cross-user access blocked for Researcher 2
    assert r2_client.get(f"/api/experiments/{exp_id}").status_code == 403
    assert r2_client.get("/admin").status_code == 403
    assert r2_client.get("/security-audit").status_code == 403
    # Researcher 2's experiment list must not include Researcher 1's experiment
    r2_exps = r2_client.get("/api/experiments").json()
    assert all(e["id"] != exp_id for e in r2_exps)

    # Admin can inspect all experiments
    a_client, _ = login_client("admin_test", "Admin#Pass123")
    assert a_client.get(f"/api/experiments/{exp_id}").status_code == 200
    assert a_client.get("/api/admin/users").status_code == 200
    assert a_client.get("/api/admin/audit").status_code == 200
