# train.py
# Compare models, tune the best one, choose the threshold and train the final model.

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config
from src.preprocessing import build_preprocessor
from src.utils import get_logger

logger = get_logger(__name__)


def get_cv():
    """Cross-validation: train data is split into 5 parts, model is tested 5 times."""
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                           random_state=config.RANDOM_STATE)


def get_xgboost():
    return XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=config.RANDOM_STATE,
    )


def compare_models(X_train, y_train):
    """Test 3 models with cross-validation and show the results."""
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=config.RANDOM_STATE),
        "XGBoost": get_xgboost(),
    }
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
               "precision": "precision", "recall": "recall", "f1": "f1"}

    results = []
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", model),
        ])
        scores = cross_validate(pipeline, X_train, y_train,
                                cv=get_cv(), scoring=scoring)
        results.append({
            "model": name,
            "roc_auc": scores["test_roc_auc"].mean(),
            "pr_auc": scores["test_pr_auc"].mean(),
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean(),
        })

    results = pd.DataFrame(results).sort_values("pr_auc", ascending=False).round(4)
    logger.info("Model comparison (cross-validation on train data):\n" + results.to_string(index=False))
    return results


def tune_xgboost(X_train, y_train):
    """Try different XGBoost settings and keep the best combination."""
    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", get_xgboost()),
    ])

    # the settings we want to try
    param_grid = {
        "classifier__n_estimators": [200, 300, 500],
        "classifier__max_depth": [3, 4, 5, 6],
        "classifier__learning_rate": [0.02, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__reg_lambda": [1, 3, 5],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=config.SEARCH_N_ITER,
        scoring="average_precision",
        cv=get_cv(),
        random_state=config.RANDOM_STATE,
    )
    search.fit(X_train, y_train)

    logger.info(f"Best settings: {search.best_params_}")
    logger.info(f"Best CV PR-AUC: {search.best_score_:.4f}")
    return search.best_estimator_


def choose_threshold(model, X_train, y_train):
    """Find the cut-off (threshold) with the best F1 score on a validation part of train data."""
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train,
        test_size=config.VAL_SIZE,
        stratify=y_train,
        random_state=config.RANDOM_STATE,
    )

    temp_model = clone(model)          # a fresh copy of the model
    temp_model.fit(X_fit, y_fit)
    y_prob = temp_model.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_val, y_prob)
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    best_index = int(np.argmax(f1_scores))
    threshold = float(thresholds[best_index])

    logger.info(f"Chosen threshold: {threshold:.4f} (validation F1: {f1_scores[best_index]:.4f})")
    return threshold


def train_final_model(model, X_train, y_train):
    """Train the best model again on the full training data."""
    final_model = clone(model)
    final_model.fit(X_train, y_train)
    logger.info("Final model trained")
    return final_model