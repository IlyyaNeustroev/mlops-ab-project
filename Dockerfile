# Airflow 2.10.5 + Python 3.11 (PyCaret 3.3.2 работает только на 3.9-3.11).
# Тяжёлые ML-библиотеки ставим в ОТДЕЛЬНЫЙ venv, чтобы не ломать зависимости самого Airflow.
FROM apache/airflow:2.10.5-python3.11

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libgomp1 curl \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /mlflow /opt/airflow/db \
 && chown -R airflow:root /mlflow /opt/airflow/db

USER airflow
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN python -m venv /opt/airflow/venv_ml \
 && /opt/airflow/venv_ml/bin/pip install --no-cache-dir --upgrade pip \
 && /opt/airflow/venv_ml/bin/pip install --no-cache-dir -r /tmp/requirements-ml.txt
