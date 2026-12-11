import os
import uuid

import httpx


API_URL = os.getenv("API_URL", "http://localhost:8000")


def test_sandbox_feedback():
    scope = {
        "request_id": uuid.uuid4().hex,
        "round_id": "e2e",
        "mode": "sandbox",
    }
    flights = [
        {"FL_DATE": "2024-02-01", "ORIGIN": "ATL", "CRS_DEP_TIME": 2100, "DISTANCE": 650},
        {"FL_DATE": "2024-02-01", "ORIGIN": "JFK", "CRS_DEP_TIME": 2230, "DISTANCE": 1100},
    ]

    response = httpx.post(
        f"{API_URL}/classify",
        json={**scope, "instances": flights},
        timeout=30,
    )
    response.raise_for_status()
    assert len(response.json()["classifications"]) == 2

    feedback = {
        "labels": ["on_time", "severe_delay"],
        "outcomes": [{"ARR_DELAY": -11.0}, {"ARR_DELAY": 88.0}],
    }

    # Simula o reenvio do mesmo feedback para o mesmo pedido de classificação.
    for _ in range(2):
        response = httpx.post(
            f"{API_URL}/labels",
            json={**scope, **feedback},
            timeout=30,
        )
        assert response.json() == {"status": "ok", "received": 2}