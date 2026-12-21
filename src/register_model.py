"""Регистрация модели в MLflow Model Registry и переходы по стадиям.

  python -m src.register_model --stage Staging      # новая модель-претендент (после проверки метрик)
  python -m src.register_model --stage Production   # только для самой первой (стартовой) модели
  python -m src.register_model --promote            # Staging -> Production (после успешного A/B)

Стадии (Staging/Production) в MLflow >= 2.9 помечены deprecated (на смену идут алиасы), но в версии 2.16
работают - задание требует именно их. Предупреждения DeprecationWarning в логах - это нормально.
"""
import argparse
import json
import time

from src import config as cfg


def _client():
    import mlflow
    from mlflow.tracking import MlflowClient

    cfg.wait_for_mlflow()
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    return mlflow, MlflowClient()


def register(stage: str) -> dict:
    mlflow, client = _client()
    info = json.loads(cfg.BEST_MODEL_INFO.read_text())
    acc = info["cv_metrics"].get("Accuracy", 0.0)

    mv = mlflow.register_model(model_uri=info["model_uri"], name=cfg.MODEL_NAME)
    for _ in range(60):                      # ждём статус READY
        mv = client.get_model_version(cfg.MODEL_NAME, mv.version)
        if mv.status == "READY":
            break
        time.sleep(1)

    # Метрики и происхождение модели кладём в теги версии, чтобы они были видны в Registry UI
    for k, v in info["cv_metrics"].items():
        client.set_model_version_tag(cfg.MODEL_NAME, mv.version, f"cv_{k}", f"{v:.4f}")
    client.set_model_version_tag(cfg.MODEL_NAME, mv.version, "algorithm", info["model_name"])
    client.set_model_version_tag(cfg.MODEL_NAME, mv.version, "run_id", info["run_id"])
    client.set_model_version_tag(cfg.MODEL_NAME, mv.version, "data_file", info["data_file"])
    client.update_model_version(
        cfg.MODEL_NAME, mv.version,
        description=f"PyCaret AutoML: {info['model_name']}, CV Accuracy={acc:.4f}, обучена {info['trained_at']}",
    )

    # Гейт качества: слабая модель в Staging не попадает
    if stage == "Staging" and acc < cfg.MIN_ACCURACY:
        status = f"rejected: CV Accuracy {acc:.3f} < MIN_ACCURACY {cfg.MIN_ACCURACY}"
    else:
        # archive_existing_versions=True: старая версия в этой же стадии уходит в Archived
        client.transition_model_version_stage(
            cfg.MODEL_NAME, mv.version, stage=stage, archive_existing_versions=True
        )
        status = f"moved to {stage}"
    result = {"model": cfg.MODEL_NAME, "version": mv.version, "cv_accuracy": round(acc, 4), "status": status}
    print(json.dumps(result, ensure_ascii=False))
    return result


def promote_staging_to_production() -> dict:
    """Staging -> Production; прежний Production автоматически уходит в Archived."""
    _, client = _client()
    staged = [v for v in client.search_model_versions(f"name='{cfg.MODEL_NAME}'") if v.current_stage == "Staging"]
    if not staged:
        raise RuntimeError("Нет версии в Staging - нечего переводить в Production")
    newest = max(staged, key=lambda v: int(v.version))
    client.transition_model_version_stage(
        cfg.MODEL_NAME, newest.version, stage="Production", archive_existing_versions=True
    )
    result = {"model": cfg.MODEL_NAME, "version": newest.version, "status": "moved to Production"}
    print(json.dumps(result))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["Staging", "Production"], default="Staging")
    ap.add_argument("--promote", action="store_true", help="перевести версию из Staging в Production")
    a = ap.parse_args()
    if a.promote:
        promote_staging_to_production()
    else:
        register(a.stage)


if __name__ == "__main__":
    main()
