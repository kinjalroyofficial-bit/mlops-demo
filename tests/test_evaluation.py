import pytest
from src.evaluation import evaluate_and_promote


class MockClient:
    def __init__(self, auc):
        self.auc = auc
        self.promoted = False

    def search_model_versions(self, query):
        return [type("obj", (), {"version": "1", "run_id": "run_1"})()]

    def set_registered_model_alias(self, name, alias, version):
        self.promoted = True


def mock_mlflow_run(auc):
    class Run:
        data = type("obj", (), {"metrics": {"auc": auc}})
    return Run()


def test_staging_promotion(monkeypatch):

    client = MockClient(auc=0.8)

    import mlflow
    monkeypatch.setattr(mlflow, "get_run", lambda x: mock_mlflow_run(0.8))

    result = evaluate_and_promote(
        client=client,
        model_name="test_model",
        version=1,
        env="staging",
        allow_prod="false",
        staging_threshold=0.7,
        prod_threshold=0.75
    )

    assert result == "staging_promoted"


def test_no_promotion_low_auc(monkeypatch):

    client = MockClient(auc=0.5)

    import mlflow
    monkeypatch.setattr(mlflow, "get_run", lambda x: mock_mlflow_run(0.5))

    result = evaluate_and_promote(
        client=client,
        model_name="test_model",
        version=1,
        env="staging",
        allow_prod="false",
        staging_threshold=0.7,
        prod_threshold=0.75
    )

    assert result == "no_promotion"