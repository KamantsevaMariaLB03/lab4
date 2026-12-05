"""Эксперимент с ансамблем или полносвязной нейронной сетью."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult

def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучение, возвращение данных, метки и метрики на тест."""
    X_train = np.asarray(data.train_features, dtype=np.float64)
    y_train = np.asarray(data.train_target, dtype=np.int64).ravel()
    X_test = np.asarray(data.test_features, dtype=np.float64)
    y_test = np.asarray(data.test_target, dtype=np.int64).ravel()

    seed = int(data.random_seed)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=7,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,)
    et = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,)
    gb = GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=seed,)
    lr = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=1000, random_state=seed),)

    ensemble = VotingClassifier(
        estimators=[
            ("rf", rf),
            ("et", et),
            ("gb", gb),
            ("lr", lr),
        ],
        voting="soft",
        weights=[2, 1, 2, 2],)

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        ensemble,)

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return EnsembleResult(
        model_name="SoftVoting(RandomForest + ExtraTrees + GradientBoosting + LogisticRegression)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),)