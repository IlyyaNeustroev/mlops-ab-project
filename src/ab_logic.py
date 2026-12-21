"""Чистая логика A/B-роутера (без Flask и MLflow) - поэтому легко тестируется."""
import csv
import threading
import zlib
from pathlib import Path

from src import config as cfg

REQUEST_FIELDS = (
    ["ts", "request_id", "user_id", "variant", "model_name", "model_version", "model_stage"]
    + cfg.FEATURES
    + ["prediction"]
    + [f"p_{c}" for c in cfg.CLASSES]
    + ["latency_ms"]
)
FEEDBACK_FIELDS = ["ts", "request_id", "y_true"]
_write_lock = threading.Lock()


def validate_split(value) -> float:
    x = float(value)
    if not 0.0 <= x <= 1.0:
        raise ValueError("split_b должен быть в диапазоне 0..1")
    return x


def choose_variant(user_id, split_b: float, rnd: float) -> str:
    """'B' получает долю split_b трафика.

    - есть user_id  -> детерминированно: user_id % 100 < split_b*100 (один пользователь всегда видит одну модель)
    - нет user_id   -> случайно (rnd - число из [0,1))
    """
    if user_id is None:
        return "B" if rnd < split_b else "A"
    try:
        bucket = int(user_id) % 100
    except (TypeError, ValueError):
        bucket = zlib.crc32(str(user_id).encode()) % 100
    return "B" if bucket < round(split_b * 100) else "A"


def append_row(path: Path, fields: list, row: dict) -> None:
    """Потокобезопасная дозапись строки в CSV (заголовок пишется при создании файла)."""
    with _write_lock:
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                wr.writeheader()
            wr.writerow(row)


def proba_vector(model, X) -> list:
    """Вероятности в порядке cfg.CLASSES; если модель не умеет predict_proba - None."""
    if not hasattr(model, "predict_proba"):
        return [None] * len(cfg.CLASSES)
    p = model.predict_proba(X)[0]
    try:
        classes = list(model.classes_)
    except Exception:
        classes = cfg.CLASSES
    mapping = {int(c): float(v) for c, v in zip(classes, p)}
    return [mapping.get(c, 0.0) for c in cfg.CLASSES]
