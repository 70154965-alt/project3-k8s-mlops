from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_NAME = "iris-classifier"
TRACKING_URI = f"sqlite:///{Path.home()}/k8s-mlops-deployment/mlops/mlflow.db"


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("project-03-iris-mlops")

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run(run_name="logreg-iris-run") as run:
        clf = LogisticRegression(max_iter=200)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = float(accuracy_score(y_test, preds))

        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("max_iter", 200)
        mlflow.log_metric("accuracy", acc)

        mlflow.sklearn.log_model(
            sk_model=clf,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

    client = MlflowClient(tracking_uri=TRACKING_URI)
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    latest_version = max(int(v.version) for v in versions)

    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=str(latest_version),
        stage="Staging",
        archive_existing_versions=False,
    )
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=str(latest_version),
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"Registered {MODEL_NAME} v{latest_version} (acc={acc:.4f}) -> Staging -> Production")


if __name__ == "__main__":
    main()
