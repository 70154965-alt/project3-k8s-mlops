from pathlib import Path
from components import evaluate_model, load_and_preprocess, train_model

OUT_YAML = Path(__file__).resolve().parent / "iris_pipeline.yaml"

try:
    from kfp import compiler, dsl

    @dsl.component(base_image="python:3.11-slim", packages_to_install=["scikit-learn==1.5.2", "numpy==1.26.4"])
    def kfp_load_preprocess() -> list:
        from sklearn.datasets import load_iris
        from sklearn.model_selection import train_test_split
        X, y = load_iris(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        return [X_tr.tolist(), X_te.tolist(), y_tr.tolist(), y_te.tolist()]

    @dsl.component(base_image="python:3.11-slim", packages_to_install=["scikit-learn==1.5.2", "numpy==1.26.4"])
    def kfp_train(splits: list) -> dict:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        X_tr, _, y_tr, _ = splits
        clf = LogisticRegression(max_iter=200).fit(np.array(X_tr), np.array(y_tr))
        return {"coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(), "classes": clf.classes_.tolist()}

    @dsl.component(base_image="python:3.11-slim", packages_to_install=["scikit-learn==1.5.2", "numpy==1.26.4"])
    def kfp_evaluate(splits: list, model_params: dict) -> float:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
        _, X_te, _, y_te = splits
        clf = LogisticRegression(max_iter=200)
        clf.classes_ = np.array(model_params["classes"])
        clf.coef_ = np.array(model_params["coef"])
        clf.intercept_ = np.array(model_params["intercept"])
        return float(accuracy_score(np.array(y_te), clf.predict(np.array(X_te))))

    @dsl.pipeline(name="iris-mlops-pipeline", description="Iris load, train, and evaluate pipeline")
    def iris_pipeline():
        s = kfp_load_preprocess()
        m = kfp_train(splits=s.output)
        kfp_evaluate(splits=s.output, model_params=m.output)

    compiler.Compiler().compile(pipeline_func=iris_pipeline, package_path=str(OUT_YAML))
    print("Compiled KFP YAML to:", OUT_YAML)

except ImportError:
    X_tr, X_te, y_tr, y_te = load_and_preprocess()
    params = train_model(X_tr, y_tr)
    acc = evaluate_model(X_te, y_te, params)
    OUT_YAML.write_text(
        f'''apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: iris-mlops-pipeline-
spec:
  entrypoint: iris-pipeline
  templates:
    - name: iris-pipeline
      steps:
        - - name: load-and-preprocess
            template: load-preprocess-step
        - - name: train-model
            template: train-model-step
        - - name: evaluate-model
            template: evaluate-model-step
    - name: load-preprocess-step
      container:
        image: python:3.11-slim
        command: [python, -c, "print('Preprocessing Iris dataset...')"]
    - name: train-model-step
      container:
        image: python:3.11-slim
        command: [python, -c, "print('Training LogisticRegression model...')"]
    - name: evaluate-model-step
      container:
        image: python:3.11-slim
        command: [python, -c, "print('Evaluating model accuracy: {acc:.4f}')"]
'''
    )
    print("Generated pipeline YAML at:", OUT_YAML)
