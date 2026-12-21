"""Flask A/B-роутер.

A = модель в стадии Production, B = модель в стадии Staging (из MLflow Model Registry).
Доля трафика на B меняется на лету через POST /admin/split - без перезапуска сервиса.

  POST /predict      {"user_id": 17, "features": {"sepal_length":5.1, ...}}
  POST /feedback     {"request_id": "...", "y_true": 1}      (истинный ответ приходит позже)
  GET|POST /admin/split   {"split_b": 0.5}
  POST /admin/reload      перечитать модели из Registry (после смены стадий)
  GET  /health
"""
import logging
import random
import threading
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
from flask import Flask, jsonify, request

from src import config as cfg
from src.ab_logic import (FEEDBACK_FIELDS, REQUEST_FIELDS, append_row, choose_variant,
                          proba_vector, validate_split)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("router")

app = Flask(__name__)
STATE = {"split_b": cfg.AB_SPLIT_B, "models": {"A": None, "B": None}}
STATE_LOCK = threading.Lock()


def load_models() -> dict:
    """Читает из Registry последние версии в стадиях Production (->A) и Staging (->B)."""
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    versions = MlflowClient().search_model_versions(f"name='{cfg.MODEL_NAME}'")
    loaded = {}
    for variant, stage in (("A", "Production"), ("B", "Staging")):
        cand = [v for v in versions if v.current_stage == stage]
        if not cand:
            loaded[variant] = None
            continue
        v = max(cand, key=lambda x: int(x.version))
        model = mlflow.sklearn.load_model(f"models:/{cfg.MODEL_NAME}/{v.version}")
        loaded[variant] = {"model": model, "version": v.version, "stage": stage}
        log.info("Вариант %s <- %s v%s (%s)", variant, cfg.MODEL_NAME, v.version, stage)
    with STATE_LOCK:
        STATE["models"] = loaded
    return {k: (v["version"] if v else None) for k, v in loaded.items()}


def _startup_load() -> None:
    """Фоновая загрузка: роутер стартует, даже если MLflow ещё поднимается или моделей пока нет."""
    for _ in range(40):
        try:
            load_models()
            return
        except Exception as exc:  # noqa: BLE001
            log.warning("Модели пока не загружены: %s", exc)
            time.sleep(5)


@app.get("/health")
def health():
    with STATE_LOCK:
        m = {k: (v["version"] if v else None) for k, v in STATE["models"].items()}
        return jsonify(status="ok", split_b=STATE["split_b"], model_versions=m)


@app.post("/predict")
def predict():
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    feats = body.get("features") or {}
    missing = [f for f in cfg.FEATURES if f not in feats]
    if missing:
        return jsonify(error=f"нет признаков: {missing}"), 400
    with STATE_LOCK:
        models, split_b = dict(STATE["models"]), STATE["split_b"]
    if not models["A"] and not models["B"]:
        return jsonify(error="модели не загружены (нет версий в Production/Staging)"), 503

    user_id = body.get("user_id")
    variant = choose_variant(user_id, split_b, random.random())
    if not models.get(variant):                      # нет Staging-модели -> весь трафик на A (и наоборот)
        variant = "A" if models["A"] else "B"
    entry = models[variant]

    X = pd.DataFrame([[float(feats[f]) for f in cfg.FEATURES]], columns=cfg.FEATURES)
    pred = entry["model"].predict(X)[0]
    pred = int(pred) if str(pred).lstrip("-").isdigit() or isinstance(pred, (int, float)) else str(pred)
    probs = proba_vector(entry["model"], X)

    rid = uuid.uuid4().hex
    row = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "request_id": rid, "user_id": user_id, "variant": variant,
        "model_name": cfg.MODEL_NAME, "model_version": entry["version"], "model_stage": entry["stage"],
        **{f: feats[f] for f in cfg.FEATURES},
        "prediction": pred,
        **{f"p_{c}": p for c, p in zip(cfg.CLASSES, probs)},
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    append_row(cfg.REQUESTS_LOG, REQUEST_FIELDS, row)
    return jsonify(request_id=rid, variant=variant, model_version=entry["version"],
                   prediction=pred, probabilities=probs)


@app.post("/feedback")
def feedback():
    body = request.get_json(force=True, silent=True) or {}
    if "request_id" not in body or "y_true" not in body:
        return jsonify(error="нужны request_id и y_true"), 400
    append_row(cfg.FEEDBACK_LOG, FEEDBACK_FIELDS, {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "request_id": body["request_id"], "y_true": body["y_true"],
    })
    return jsonify(status="ok")


@app.route("/admin/split", methods=["GET", "POST"])
def split():
    if request.method == "POST":
        try:
            value = validate_split((request.get_json(force=True, silent=True) or {}).get("split_b"))
        except (TypeError, ValueError) as exc:
            return jsonify(error=str(exc)), 400
        with STATE_LOCK:
            STATE["split_b"] = value
        log.info("Доля трафика на B = %.0f%%", value * 100)
    with STATE_LOCK:
        return jsonify(split_b=STATE["split_b"], split_a=round(1 - STATE["split_b"], 4))


@app.post("/admin/reload")
def reload_models():
    try:
        return jsonify(status="reloaded", model_versions=load_models())
    except Exception as exc:  # noqa: BLE001
        return jsonify(error=str(exc)), 500


threading.Thread(target=_startup_load, daemon=True).start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
