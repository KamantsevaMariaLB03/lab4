import json
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ensemble_models import run_ensemble_experiment
from grader_contracts.ensembles import EnsembleInput

def evaluate_candidate(name, estimator, X_train, y_train, X_test, y_test, cv):
    cv_auc = float(np.mean(cross_val_score(estimator, X_train, y_train, cv=cv, scoring="roc_auc")))
    estimator.fit(X_train, y_train)
    probs = estimator.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "model_name": name,
        "cv_roc_auc": round(cv_auc, 6),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 6),
        "accuracy": round(float(accuracy_score(y_test, preds)), 6),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 6),}

def main():
    df = pd.read_csv("german.csv", sep=None, engine="python")
    target_col = df.columns[0] # Creditability
    y = df[target_col].to_numpy(dtype=np.int64)
    if set(np.unique(y)) == {1, 2}:
        y = (y == 1).astype(np.int64)

    X = pd.get_dummies(df.drop(columns=[target_col]), drop_first=True).to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = [
        (
            "RandomForest (n=200, max_depth=7)",
            make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(n_estimators=200, max_depth=7, min_samples_leaf=3, random_state=42),),),
        (
            "ExtraTrees (n=200, max_depth=8)",
            make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42),),),
        (
            "GradientBoosting (lr=0.05, depth=3)",
            make_pipeline(
                SimpleImputer(strategy="median"),
                GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42),),),
        (
            "HistGradientBoosting (max_iter=120)",
            HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_depth=4, random_state=42),),
        (
            "AdaBoost (n=100, lr=0.5)",
            make_pipeline(
                SimpleImputer(strategy="median"),
                AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42),),),
        (
            "MLPClassifier (64-32, alpha=1.0)",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=500, early_stopping=True, random_state=42),),),]

    experiments = [
        evaluate_candidate(name, est, X_train, y_train, X_test, y_test, cv)
        for name, est in candidates]

    final_res = run_ensemble_experiment(
        EnsembleInput(
            train_features=X_train,
            train_target=y_train,
            test_features=X_test,
            test_target=y_test,
            random_seed=42,))

    final_summary = {
        "model_name": final_res.model_name,
        "roc_auc": round(final_res.roc_auc, 6),
        "accuracy": round(final_res.accuracy, 6),
        "precision": round(final_res.precision, 6),
        "recall": round(final_res.recall, 6),
        "f1": round(final_res.f1, 6),}

    output = {
        "selected_model": final_summary,
        "experiments": experiments,}

    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(json.dumps(output, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()