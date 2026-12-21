"""Проверка data drift: reference.csv (обучающие) vs current.csv (текущие).

Для каждого признака считаем три метрики: PSI, KS-тест, изменение среднего (%).
Решение о drift принимается по МАКСИМАЛЬНОМУ PSI среди признаков (порог PSI_THRESHOLD, по умолчанию 0.2).

ВАЖНО для Airflow: ПОСЛЕДНЯЯ строка stdout - это JSON с результатом. BashOperator кладёт
последнюю строку вывода в XCom, и следующая задача (ветвление) читает именно её.
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config as cfg


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Границы корзин - квантили ЭТАЛОННОЙ выборки."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    eps = 1e-4  # защита от log(0) и деления на 0 в пустых корзинах
    p = np.histogram(ref, edges)[0] / len(ref) + eps
    q = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def compute(ref_df: pd.DataFrame, cur_df: pd.DataFrame, threshold: float) -> dict:
    feats = {}
    for f in cfg.FEATURES:
        r, c = ref_df[f].to_numpy(float), cur_df[f].to_numpy(float)
        ks = ks_2samp(r, c)
        feats[f] = {
            "psi": round(psi(r, c), 4),
            "ks_stat": round(float(ks.statistic), 4),
            "ks_pvalue": float(ks.pvalue),
            "mean_change_pct": round(float((c.mean() - r.mean()) / (abs(r.mean()) + 1e-9) * 100), 2),
        }
    max_psi = max(v["psi"] for v in feats.values())
    return {
        "max_psi": max_psi,
        "threshold": threshold,
        "drift_detected": bool(max_psi > threshold),
        "drifted_features": [k for k, v in feats.items() if v["psi"] > threshold],
        "features": feats,
        "n_reference": len(ref_df),
        "n_current": len(cur_df),
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=str(cfg.REFERENCE_CSV))
    ap.add_argument("--current", default=str(cfg.CURRENT_CSV))
    ap.add_argument("--threshold", type=float, default=cfg.PSI_THRESHOLD)
    a = ap.parse_args()

    result = compute(pd.read_csv(a.reference), pd.read_csv(a.current), a.threshold)
    (cfg.REPORTS_DIR / "drift_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print("Признак              PSI     KS-stat  KS-p        Δсреднего,%")
    for f, v in result["features"].items():
        print(f"{f:<20} {v['psi']:<7} {v['ks_stat']:<8} {v['ks_pvalue']:<11.3g} {v['mean_change_pct']}")
    # Последняя строка stdout -> XCom
    short = {k: result[k] for k in ("max_psi", "threshold", "drift_detected", "drifted_features")}
    print(json.dumps(short))


if __name__ == "__main__":
    main()
