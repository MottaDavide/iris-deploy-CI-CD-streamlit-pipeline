# src/training/train_iris.py
import os
import mlflow
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
from sklearn.datasets import load_iris

# === Config ===
EXPERIMENT_PATH = os.getenv("MLFLOW_EXPERIMENT", "/My_First_MLOps_Experiment")
REGISTERED_MODEL_NAME = os.getenv(
    "REGISTERED_MODEL_NAME",
    "sbx-supplychain.default.My_Iris_Logistic_Regression_Model"
)
PROMOTE_TO_STAGE = os.getenv("PROMOTE_TO_STAGE", "")  # "Staging" | "Production" | ""

def main():
    # 0) MLflow: esperimento + registry UC
    mlflow.set_experiment(EXPERIMENT_PATH)
    mlflow.set_registry_uri("databricks-uc")

    # 1) Dati
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2) Training + logging
    with mlflow.start_run() as run:
        l1_ratio = 0.5
        model = LogisticRegression(
            solver="saga",
            penalty="elasticnet",
            l1_ratio=l1_ratio,
            max_iter=1000,
            random_state=42
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")

        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # Firma + example -> payload corretto nel Serving
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.iloc[:5],
            pip_requirements="requirements.txt",
        )

        # 3) Registrazione nel Model Registry (Unity Catalog)
        model_uri = f"runs:/{run.info.run_id}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

        print(f"Registered model: {REGISTERED_MODEL_NAME} v{mv.version}")
        print(f"Run ID: {run.info.run_id} | accuracy={acc:.4f} | f1={f1:.4f}")

        # 4) (Opzionale) Promozione di stage
        if PROMOTE_TO_STAGE in {"Staging", "Production"}:
            from mlflow.tracking import MlflowClient
            client = MlflowClient()
            client.transition_model_version_stage(
                name=REGISTERED_MODEL_NAME,
                version=mv.version,
                stage=PROMOTE_TO_STAGE,
                archive_existing_versions=False
            )
            print(f"Promoted to stage: {PROMOTE_TO_STAGE}")

if __name__ == "__main__":
    main()