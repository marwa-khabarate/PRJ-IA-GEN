"""Enregistre la comparaison du reranker dans un registre MLflow local."""

import json
import os
import argparse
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


def export_latest():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(EVALUATION / 'mlflow.sqlite3').as_posix()}")
    name = "MaintiDoc · Validation V2"
    experiment = mlflow.get_experiment_by_name(name)
    experiment_id = (experiment.experiment_id if experiment else
                     mlflow.create_experiment(name, artifact_location=(EVALUATION / "mlflow-artifacts").as_uri()))
    recipe = EVALUATION / "recette-v2.json"
    if recipe.is_file():
        report = json.loads(recipe.read_text(encoding="utf-8"))
        with mlflow.start_run(experiment_id=experiment_id, run_name="recette-v2") as run:
            mlflow.log_param("corpus", "synthétique")
            for category, metrics in report["summary"].items():
                mlflow.log_metrics({f"{category}_{key}": value for key, value in metrics.items()})
            mlflow.log_artifact(str(recipe))
            print(f"recette-v2 · {run.info.run_id}", flush=True)
    report_path = EVALUATION / "lora" / "metrics.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        with mlflow.start_run(experiment_id=experiment_id, run_name="lora") as run:
            mlflow.log_params({"model": report["model"], "revision": report["revision"],
                               "device": report["device"], "human_verified_only": report["human_verified_only"],
                               **report["counts"]})
            for mode in ("pretrained", "lora"):
                for split, metrics in report[mode].items():
                    mlflow.log_metrics({f"{mode}_{split}_{key.replace('@', '_at_')}": value
                                        for key, value in metrics.items()})
            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(report_path.parent / "adapter_config.json"))
            mlflow.log_artifact(str(report_path.parent / "adapter_model.safetensors"))
            print(f"lora · {run.info.run_id}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latest", action="store_true")
    args = parser.parse_args()
    export_latest() if args.latest else export()
