from __future__ import annotations

from tests.conftest import login_client


def test_fault_injection_reproducibility_and_traces():
    client, csrf = login_client("res_one", "ResOne#Pass123")
    payload = {
        "stage": "PREPROCESSING",
        "fault_type": "scale_mismatch",
        "severity": 0.8,
        "seed": 77,
        "observability_level": "L3",
    }
    r1 = client.post("/api/experiments", headers={"X-CSRF-Token": csrf}, json=payload)
    r2 = client.post("/api/experiments", headers={"X-CSRF-Token": csrf}, json=payload)
    assert r1.status_code == 201 and r2.status_code == 201
    assert r1.json()["output_hash"] == r2.json()["output_hash"]

    # Trace endpoint respects observability level filtering
    run_id = r1.json()["faulty_run_id"]
    tr_l0 = client.get(f"/api/runs/{run_id}/trace?level=L0").json()
    tr_l3 = client.get(f"/api/runs/{run_id}/trace?level=L3").json()
    assert len(tr_l0["traces"]) == 1
    assert len(tr_l3["traces"]) == 4
