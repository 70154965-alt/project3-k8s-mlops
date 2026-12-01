from typing import Tuple
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def load_and_preprocess() -> Tuple[list, list, list, list]:
    """Component A: Load Iris dataset and split into train/test sets."""
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train.tolist(), X_test.tolist(), y_train.tolist(), y_test.tolist()


def train_model(X_train: list, y_train: list) -> dict:
    """Component B: Train LogisticRegression classifier and return weights/params."""
    clf = LogisticRegression(max_iter=200)
    clf.fit(np.array(X_train), np.array(y_train))
    return {
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
        "classes": clf.classes_.tolist(),
    }


def evaluate_model(X_test: list, y_test: list, model_params: dict) -> float:
    """Component C: Evaluate model accuracy on test split."""
    clf = LogisticRegression(max_iter=200)
    clf.classes_ = np.array(model_params["classes"])
    clf.coef_ = np.array(model_params["coef"])
    clf.intercept_ = np.array(model_params["intercept"])
    preds = clf.predict(np.array(X_test))
    acc = float(accuracy_score(np.array(y_test), preds))
    print(f"Test Accuracy: {acc:.4f}")
    return acc
