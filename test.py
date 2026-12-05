import numpy as np
from grader_contracts.ensembles import EnsembleInput
from ensemble_models import run_ensemble_experiment

def test_run_ensemble_experiment_contract_and_reproducibility():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(160, 6))
    y_train = (X_train[:, 0] + 0.8 * X_train[:, 1] - 0.5 * X_train[:, 2] > 0).astype(int)
    X_test = rng.normal(size=(40, 6))
    y_test = (X_test[:, 0] + 0.8 * X_test[:, 1] - 0.5 * X_test[:, 2] > 0).astype(int)

    data = EnsembleInput(
        train_features=X_train,
        train_target=y_train,
        test_features=X_test,
        test_target=y_test,
        random_seed=42)

    res1 = run_ensemble_experiment(data)
    res2 = run_ensemble_experiment(data)

    assert isinstance(res1.model_name, str) and len(res1.model_name) > 0
    assert res1.probabilities.shape == (40,)
    assert res1.predictions.shape == (40,)
    assert np.all((res1.probabilities >= 0.0) & (res1.probabilities <= 1.0))
    assert set(np.unique(res1.predictions)).issubset({0, 1})
    assert np.allclose(res1.probabilities, res2.probabilities)

    for metric in (res1.roc_auc, res1.accuracy, res1.precision, res1.recall, res1.f1):
        assert 0.0 <= metric <= 1.0
    assert res1.roc_auc > 0.85
