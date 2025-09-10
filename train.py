# cloudbees-mlops/train.py
import os, json, joblib, hashlib, time, subprocess
from pathlib import Path
from datetime import datetime

import mlflow
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

RUN_DIR = Path(__file__).parent
MODELS_DIR = RUN_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def get_git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

def main():
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    model = LogisticRegression(max_iter=500, n_jobs=None)
    t0 = time.time()
    model.fit(Xtr, ytr)
    train_seconds = time.time() - t0

    yhat = model.predict(Xte)
    acc = accuracy_score(yte, yhat)
    f1 = f1_score(yte, yhat, average="macro")

    artifact_path = MODELS_DIR / "model.pkl"
    joblib.dump(model, artifact_path)

    # Simple semantic-ish version: date + short SHA
    git_sha = get_git_sha()
    version = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{git_sha[:7]}"

    meta = {
        "version": version,
        "git_sha": git_sha,
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "metrics": {"accuracy": acc, "f1_macro": f1, "train_seconds": train_seconds},
    }
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))

    # MLflow logging
    mlflow.set_experiment("/cloudbees-mlops-demo")
    with mlflow.start_run(run_name=f"iris-logreg-{version}") as run:
        mlflow.log_params({"estimator": "LogisticRegression", "max_iter": 500})
        mlflow.log_metrics({"accuracy": acc, "f1_macro": f1, "train_seconds": train_seconds})
        mlflow.set_tags({"git_sha": git_sha, "model_version": version})
        mlflow.log_artifact(str(artifact_path))
        mlflow.log_artifact(str(MODELS_DIR / "model_meta.json"))

    print(f"Trained model saved to {artifact_path}")
    print(f"Metrics: acc={acc:.4f} f1_macro={f1:.4f}  version={version}")

if __name__ == "__main__":
    main()
