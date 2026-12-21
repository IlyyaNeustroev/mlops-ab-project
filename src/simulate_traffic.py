"""Имитация пользователей: шлёт запросы на роутер и затем присылает истинные ответы (feedback).

  python -m src.simulate_traffic --n 600
"""
import argparse
import collections

import numpy as np
import pandas as pd
import requests

from src import config as cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="сколько запросов отправить")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--url", default=cfg.ROUTER_URL)
    a = ap.parse_args()

    df = pd.read_csv(cfg.TRAFFIC_CSV).sample(n=a.n, random_state=a.seed).reset_index(drop=True)
    users = np.random.default_rng(a.seed).integers(1, 10_001, size=a.n)
    sess = requests.Session()
    cnt, errors = collections.Counter(), 0

    for (_, row), uid in zip(df.iterrows(), users):
        feats = {f: float(row[f]) for f in cfg.FEATURES}
        r = sess.post(f"{a.url}/predict", json={"user_id": int(uid), "features": feats}, timeout=10)
        if r.status_code != 200:
            errors += 1
            if errors == 1:
                print("Ошибка роутера:", r.status_code, r.text)
            continue
        out = r.json()
        cnt[out["variant"]] += 1
        # В реальной системе истинный ответ приходит позже; здесь шлём сразу
        sess.post(f"{a.url}/feedback", json={"request_id": out["request_id"], "y_true": int(row[cfg.TARGET])}, timeout=10)

    print(f"Отправлено: {a.n}, ошибок: {errors}, распределение по вариантам: {dict(cnt)}")


if __name__ == "__main__":
    main()
