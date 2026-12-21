"""DAG: мониторинг drift -> (если drift) AutoML-переобучение -> регистрация в Staging -> обновление роутера.

Схема:
  wait_for_current_data -> check_drift -> decide -> (drift)    train_automl -> register_model -> reload_router -> end
                                                  -> (no drift) no_drift ---------------------------------------> end

Ключевые нюансы:
* Тяжёлые библиотеки (PyCaret, MLflow) живут в отдельном venv (/opt/airflow/venv_ml), поэтому задачи
  запускаются через BashOperator этим интерпретатором - так зависимости Airflow и PyCaret не конфликтуют.
* check_drift печатает JSON последней строкой -> BashOperator кладёт её в XCom -> decide парсит и ветвится.
* Расписание - раз в сутки; DAG можно запустить и вручную (Trigger DAG).
* Параметры (порог PSI и т.д.) берутся из .env, который проброшен в контейнер.
"""
import json
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.sensors.python import PythonSensor

PROJECT = "/opt/airflow/project"
PY = "/opt/airflow/venv_ml/bin/python"
ROUTER_URL = os.getenv("ROUTER_URL", "http://router:5000")


def _run(module: str, args: str = "") -> str:
    return f"cd {PROJECT} && {PY} -m {module} {args}"


def _current_data_ready() -> bool:
    """Сенсор: ждём появления файла со свежими данными."""
    return os.path.exists(f"{PROJECT}/data/current.csv") and os.path.exists(f"{PROJECT}/data/reference.csv")


def _decide(ti) -> str:
    raw = ti.xcom_pull(task_ids="check_drift")          # последняя строка stdout задачи check_drift
    result = json.loads(raw)
    print("Результат проверки drift:", result)
    return "train_automl" if result["drift_detected"] else "no_drift"


def _reload_router() -> None:
    import requests
    try:
        r = requests.post(f"{ROUTER_URL}/admin/reload", timeout=120)
        print("Роутер:", r.status_code, r.text)
    except Exception as exc:  # роутер не критичен для обучения - не валим DAG
        print("Не удалось обновить роутер:", exc)


default_args = {"owner": "mlops", "retries": 0}

with DAG(
    dag_id="drift_retrain_dag",
    description="Мониторинг data drift и автоматическое переобучение (PyCaret + MLflow)",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "drift", "pycaret"],
) as dag:

    wait_for_current_data = PythonSensor(
        task_id="wait_for_current_data",
        python_callable=_current_data_ready,
        poke_interval=10,
        timeout=300,
        mode="poke",
    )

    check_drift = BashOperator(
        task_id="check_drift",
        bash_command=_run("src.drift"),
    )

    decide = BranchPythonOperator(task_id="decide", python_callable=_decide)

    no_drift = EmptyOperator(task_id="no_drift")

    train_automl = BashOperator(
        task_id="train_automl",
        bash_command=_run("src.train_automl", "--data data/current.csv"),
        execution_timeout=timedelta(minutes=40),
    )

    register_model = BashOperator(
        task_id="register_model",
        bash_command=_run("src.register_model", "--stage Staging"),
    )

    reload_router = PythonOperator(task_id="reload_router", python_callable=_reload_router)

    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    wait_for_current_data >> check_drift >> decide
    decide >> no_drift >> end
    decide >> train_automl >> register_model >> reload_router >> end
