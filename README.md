# MLOps: drift -> AutoML (PyCaret) -> MLflow Registry -> A/B-тест (Flask)

Стек: Docker Compose (MLflow + Airflow 2.10.5 + Flask-роутер), Python 3.11, PyCaret 3.3.2, MLflow 2.16.0.

## Структура
- `dags/drift_retrain_dag.py` - Airflow DAG (drift -> AutoML -> Staging -> reload роутера)
- `src/make_data.py` - учебные данные Iris (reference / current с дрейфом / traffic)
- `src/drift.py` - PSI, KS-тест, изменение среднего
- `src/train_automl.py` - PyCaret: setup -> compare_models -> finalize -> save_model, лог в MLflow
- `src/register_model.py` - регистрация в Model Registry, Staging / Production
- `app.py` - Flask A/B-роутер (динамическая доля трафика, логирование)
- `src/simulate_traffic.py` - имитация пользователей
- `src/analyze_ab.py` - метрики, тесты значимости, решение, отчёт `reports/ab_report.md`
- `.env` - все параметры; `logs/` - логи запросов; `models/` - сохранённая модель; `reports/` - отчёты

## Быстрый старт (PowerShell, из корня проекта)
    docker compose build
    docker compose up -d
    function ml { docker compose exec -w /opt/airflow/project airflow /opt/airflow/venv_ml/bin/python @args }
    ml -m src.make_data
    ml -m src.train_automl --data data/reference.csv
    ml -m src.register_model --stage Production
    docker compose exec airflow airflow dags unpause drift_retrain_dag
    ml -m src.simulate_traffic --n 600
    ml -m src.analyze_ab --promote

UI: Airflow http://localhost:8080 (admin/admin), MLflow http://localhost:5001, роутер http://localhost:5050/health
