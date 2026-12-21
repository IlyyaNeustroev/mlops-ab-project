"""AutoML на PyCaret: setup -> compare_models -> finalize_model -> save_model, всё без ручных шагов.

Что происходит:
1. setup(..., log_experiment=True) - PyCaret сам пишет все эксперименты (метрики, параметры) в MLflow.
2. compare_models - кросс-валидация десятка алгоритмов, лучший отбирается по метрике (по умолчанию Accuracy).
3. finalize_model - дообучение лучшей модели на ВСЕХ данных.
4. save_model - локальная копия models/best_model.pkl.
5. Отдельным прогоном "final-..." в MLflow логируем ЧИСТУЮ модель (log_model) + гиперпараметры + метрики
   кросс-валидации - именно этот run потом регистрируется в Model Registry (src/register_model.py).
"""
import argparse
import json
import re
from datetime import datetime, timezone

import pandas as pd

from src import config as cfg


def clean_metric_name(name: str) -> str:
    # MLflow не принимает скобки и т.п. ("TT (Sec)" -> "TT_Sec")
    return re.sub(r"[^0-9A-Za-z_.\- /]", "", name).strip().replace(" ", "_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(cfg.CURRENT_CSV), help="CSV с признаками и колонкой species")
    ap.add_argument("--metric", default="Accuracy", help="метрика отбора лучшей модели")
    a = ap.parse_args()

    cfg.wait_for_mlflow()
    import mlflow
    import mlflow.sklearn
    from pycaret.classification import compare_models, finalize_model, pull, save_model, setup

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    df = pd.read_csv(a.data)
    print(f"Данные: {a.data}, строк: {len(df)}")

    setup(
        data=df,
        target=cfg.TARGET,
        session_id=cfg.SEED,
        train_size=0.8,
        fold=5,
        n_jobs=1,                 # на маленьком датасете параллелизм только мешает
        html=False,
        verbose=False,
        memory=False,
        log_experiment=True,      # <- автологирование в MLflow
        experiment_name=cfg.EXPERIMENT_NAME,
        experiment_custom_tags={"data_file": str(a.data)},
        log_plots=False,
        log_data=False,
        system_log=str(cfg.LOGS_DIR / "pycaret.log"),
    )

    # svm/ridge не умеют predict_proba -> без вероятностей не посчитать ROC-AUC в A/B-анализе
    best = compare_models(sort=a.metric, n_select=1, exclude=["svm", "ridge", "dummy"], verbose=False)
    board = pull()                      # таблица лидеров; первая строка = лучшая модель
    board.to_csv(cfg.REPORTS_DIR / "leaderboard.csv")
    top = board.iloc[0]
    print("Лучшая модель:", top["Model"])
    print(board.head(5).to_string())

    final = finalize_model(best)
    save_model(final, str(cfg.MODELS_DIR / "best_model"))   # -> models/best_model.pkl

    metrics = {}
    for col, val in top.items():
        if isinstance(val, (int, float)) and col != "TT (Sec)":
            metrics[clean_metric_name(col)] = float(val)

    while mlflow.active_run():           # на случай, если PyCaret оставил открытый run
        mlflow.end_run()
    mlflow.set_experiment(cfg.EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"final-{top['Model']}") as run:
        mlflow.set_tags({"role": "candidate", "framework": "pycaret", "data_file": str(a.data)})
        mlflow.log_param("model_class", type(best).__name__)
        mlflow.log_param("train_rows", len(df))
        for k, v in list(best.get_params().items())[:90]:
            mlflow.log_param(f"hp_{k}", str(v)[:250])
        mlflow.log_metrics({f"cv_{k}": v for k, v in metrics.items()})
        mlflow.log_artifact(str(cfg.REPORTS_DIR / "leaderboard.csv"))
        mlflow.sklearn.log_model(
            final,
            artifact_path="model",
            pip_requirements=["pycaret==3.3.2", "mlflow==2.16.0"],
        )
        run_id = run.info.run_id

    info = {
        "run_id": run_id,
        "model_uri": f"runs:/{run_id}/model",
        "model_name": str(top["Model"]),
        "cv_metrics": metrics,
        "data_file": str(a.data),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    cfg.BEST_MODEL_INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print("Готово:", json.dumps({k: info[k] for k in ("run_id", "model_name")}))


if __name__ == "__main__":
    main()
