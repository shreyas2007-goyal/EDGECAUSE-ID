from __future__ import annotations

from tests.conftest import login_client


def test_matched_fault_pair_and_ablation_study():
    client, csrf = login_client("res_one", "ResOne#Pass123")

    r_pair = client.post(
        "/api/identifiability/matched-pair",
        headers={"X-CSRF-Token": csrf},
        json={"tolerance": 1e-5},
    )
    assert r_pair.status_code == 200
    data = r_pair.json()
    assert data["model_inputs_equivalent"] is True
    assert data["max_abs_diff"] <= 1e-5
    assert data["scenario_a"]["s1_ch0_zero_fraction"] > 0.9
    assert data["scenario_b"]["s1_ch0_zero_fraction"] < 0.1

    r_abl = client.post(
        "/api/identifiability/ablation",
        headers={"X-CSRF-Token": csrf},
        json={"method": "INSTRUMENTATION_AWARE", "num_samples": 2, "seed": 42},
    )
    assert r_abl.status_code == 200
    levels = r_abl.json()["levels"]
    assert [l["level"] for l in levels] == ["L0", "L1", "L2", "L3"]
