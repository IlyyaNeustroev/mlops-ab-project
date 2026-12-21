"""Единая точка конфигурации. Все параметры берутся из переменных окружения (.env)."""
import os
import time
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(os.getenv("PROJECT_DIR", Path(__file__).resolve().parents[1]))
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
LOGS_DIR = PROJECT_DIR / "logs"
REPORTS_DIR = PROJECT_DIR / "reports"
for _d in (DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

REFERENCE_CSV = DATA_DIR / "reference.csv"   # данные, на которых обучена Production-модель
CURRENT_CSV = DATA_DIR / "current.csv"       # свежие размеченные данные (с дрейфом)
TRAFFIC_CSV = DATA_DIR / "traffic.csv"       # "живой" трафик для A/B-теста (модель его не видела)
REQUESTS_LOG = LOGS_DIR / "requests.csv"     # лог всех запросов роутера
FEEDBACK_LOG = LOGS_DIR / "feedback.csv"     # истинные ответы (приходят позже запроса)
BEST_MODEL_INFO = MODELS_DIR / "best_model_info.json"

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"
CLASSES = [0, 1, 2]
SEED = 42

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
ROUTER_URL = os.getenv("ROUTER_URL", "http://router:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "iris-classifier")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "iris-automl")

PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.2"))
MIN_ACCURACY = float(os.getenv("MIN_ACCURACY", "0.85"))
AB_SPLIT_B = float(os.getenv("AB_SPLIT_B", "0.3"))
ALPHA = float(os.getenv("ALPHA", "0.05"))
MIN_SAMPLES = int(os.getenv("MIN_SAMPLES_PER_VARIANT", "100"))
COST_CORRECT = float(os.getenv("COST_CORRECT", "1"))
COST_WRONG = float(os.getenv("COST_WRONG", "-5"))


def wait_for_mlflow(timeout: int = 120) -> None:
    """Ждём, пока поднимется MLflow-сервер (контейнеры стартуют не мгновенно)."""
    url = MLFLOW_TRACKING_URI.rstrip("/") + "/health"
    end = time.time() + timeout
    while True:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            if time.time() > end:
                raise RuntimeError(f"MLflow недоступен: {url}")
            time.sleep(3)
