import inspect
from src import model_training


def test_model_training_code_present():

    source = inspect.getsource(model_training.train_model)

    assert "RandomForestClassifier" in source
    assert "CrossValidator" in source
    assert "Pipeline" in source