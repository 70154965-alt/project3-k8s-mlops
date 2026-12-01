import json
import urllib.error
import urllib.request
from serve_model import load_production_model

URL = "http://localhost:18080/predict"

SAMPLES = [
    [5.1, 3.5, 1.4, 0.2],  # Setosa-like features
    [6.0, 2.7, 4.5, 1.5],  # Versicolor-like features
    [6.9, 3.1, 5.4, 2.1],  # Virginica-like features
]


def predict_via_k8s(samples):
    payload = json.dumps({"features": samples}).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def predict_via_mlflow(samples):
    model = load_production_model()
    preds = model.predict(samples).tolist()
    return {"prediction": preds, "served_by": "mlflow-production-model"}


def main():
    for i, sample in enumerate(SAMPLES, start=1):
        try:
            res = predict_via_k8s([sample])
        except (urllib.error.URLError, TimeoutError):
            res = predict_via_mlflow([sample])
        print(f"Sample {i} {sample} -> {res}")


if __name__ == "__main__":
    main()
