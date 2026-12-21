"""Генерация учебных данных на основе Iris.

reference.csv - исходное распределение (на нём обучается первая Production-модель).
current.csv   - "свежие" данные с ДРЕЙФОМ (имитируем смену калибровки сенсора:
                petal_length +0.8, petal_width +0.3; метки классов не меняются).
traffic.csv   - ещё одна выборка из того же дрейфующего распределения для A/B-теста.

Запуск:  python -m src.make_data            (все три файла)
         python -m src.make_data --no-drift (только current.csv БЕЗ дрейфа - проверка ветки "дрейфа нет")
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from src import config as cfg

SHIFT = {"petal_length": 0.8, "petal_width": 0.3}


def base_frame() -> pd.DataFrame:
    df = load_iris(as_frame=True).frame
    df.columns = cfg.FEATURES + [cfg.TARGET]
    return df


def sample(n: int, seed: int, shift: bool) -> pd.DataFrame:
    """Бутстрэп из 150 строк Iris + небольшой шум => n строк (Iris сам по себе слишком мал для A/B)."""
    rng = np.random.default_rng(seed)
    base = base_frame()
    out = base.sample(n=n, replace=True, random_state=seed).reset_index(drop=True)
    for f in cfg.FEATURES:
        out[f] = out[f] + rng.normal(0, 0.1 * base[f].std(), size=n)
        if shift and f in SHIFT:
            out[f] = out[f] + SHIFT[f]
    out[cfg.FEATURES] = out[cfg.FEATURES].round(3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-drift", action="store_true", help="сделать current.csv без дрейфа")
    a = ap.parse_args()
    if a.no_drift:
        sample(1000, 2, shift=False).to_csv(cfg.CURRENT_CSV, index=False)
        print("current.csv записан БЕЗ дрейфа")
        return
    sample(1500, 1, shift=False).to_csv(cfg.REFERENCE_CSV, index=False)
    sample(1000, 2, shift=True).to_csv(cfg.CURRENT_CSV, index=False)
    sample(1500, 3, shift=True).to_csv(cfg.TRAFFIC_CSV, index=False)
    print("Созданы:", cfg.REFERENCE_CSV.name, cfg.CURRENT_CSV.name, cfg.TRAFFIC_CSV.name)


if __name__ == "__main__":
    main()
