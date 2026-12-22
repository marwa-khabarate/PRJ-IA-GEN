"""Enregistre la comparaison du reranker dans un registre MLflow local."""

import json
import os
from pathlib import Path

EVALUATION = Path(__file__).resolve().parent / "artifacts" / "maintenance" / "evaluation"


def export():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    metrics = json.loads((EVALUATION / "metrics.json").read_text(encoding="utf-8"))
    weights = json.loads((EVALUATION / "reranker.json").read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(f"sqlite:///{(EVALUATION / 'mlflow.sqlite3').as_posix()}")
    name = "MaintiDoc · Reranker"
    experiment = mlflow.get_experiment_by_name(name)
    experiment_id = (experiment.experiment_id if experiment else
                     mlflow.create_experiment(name, artifact_location=(EVALUATION / "mlflow-artifacts").as_uri()))
    for mode in metrics["test"]:
        with mlflow.start_run(experiment_id=experiment_id, run_name=mode) as run:
            mlflow.log_params({"mode": mode, "encoder_revision": weights["revision"],
                               "test_questions": 30, "corpus": "synthétique"})
            for split in metrics:
                mlflow.log_metrics({f"{split}_{name.replace('@', '_at_')}": value
                                    for name, value in metrics[split][mode].items()})
            mlflow.log_artifact(str(EVALUATION / "rapport.md"))
            if mode == "adapted":
                mlflow.log_artifact(str(EVALUATION / "reranker.json"))
            print(f"{mode} · {run.info.run_id}", flush=True)


if __name__ == "__main__":
    export()
