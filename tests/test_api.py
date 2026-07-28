"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api import app


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


class TestJudgeEndpoint:
    def test_judge_single(self, client):
        payload = {
            "case": {
                "id": "api_test_1",
                "input": "What is 2+2?",
                "model_output": "4",
            }
        }
        response = client.post("/judge", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["case_id"] == "api_test_1"
        assert "judge_output" in data

    def test_judge_with_mode(self, client):
        payload = {
            "case": {
                "id": "api_test_2",
                "input": "Explain gravity.",
                "model_output": "Gravity is a force.",
                "expected_output": "Gravity attracts masses.",
            },
            "mode": "reference_based",
        }
        response = client.post("/judge", json=payload)
        assert response.status_code == 200


class TestEvaluateEndpoint:
    def test_evaluate_suite_path(self, client):
        payload = {"suite_path": "data/test_suite.json"}
        response = client.post("/evaluate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "run_id" in data
        assert "aggregate_metrics" in data


class TestMetricsEndpoint:
    def test_list_metrics(self, client):
        client.post("/evaluate", json={"suite_path": "data/test_suite.json"})
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "reports" in data


class TestReportsEndpoint:
    def test_list_reports(self, client):
        client.post("/evaluate", json={"suite_path": "data/test_suite.json"})
        response = client.get("/reports")
        assert response.status_code == 200
        data = response.json()
        assert "reports" in data

    def test_get_report_by_id(self, client):
        eval_response = client.post(
            "/evaluate", json={"suite_path": "data/test_suite.json"}
        )
        run_id = eval_response.json()["run_id"]
        response = client.get(f"/reports/{run_id}")
        assert response.status_code == 200

    def test_get_nonexistent_report(self, client):
        response = client.get("/reports/nonexistent-id")
        assert response.status_code == 404


class TestCompareEndpoint:
    def test_compare_models(self, client):
        payload = {
            "cases": [
                {
                    "id": "cmp_1",
                    "input": "Compare",
                    "model_output": "Answer A is detailed and correct.",
                    "model_output_b": "Answer B.",
                }
            ],
            "model_a_name": "GPT-4",
            "model_b_name": "Claude",
        }
        response = client.post("/compare", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "winner_declaration" in data
