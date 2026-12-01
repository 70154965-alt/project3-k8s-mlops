from pathlib import Path
import mlflow.pyfunc

MODEL_NAME = "iris-classifier"
TRACKING_URI = f"sqlite:///{Path.home()}/k8s-mlops-deployment/mlops/mlflow.db"


def load_production_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    model_uri = f"models:/{MODEL_NAME}/Production"
    return mlflow.pyfunc.load_model(model_uri)


if __name__ == "__main__":
    model = load_production_model()
    sample = [[5.1, 3.5, 1.4, 0.2]]
    print("Loaded Production model. Sample prediction:", model.predict(sample).tolist())
