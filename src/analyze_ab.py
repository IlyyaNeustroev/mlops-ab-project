"""Анализ результатов A/B-теста: ML-метрики, статистическая значимость, бизнес-метрики, решение.

  python -m src.analyze_ab               # только отчёт
  python -m src.analyze_ab --promote     # + перевод Staging -> Production, если решение PROMOTE
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

from src import config as cfg


def load_joined() -> pd.DataFrame:
    req = pd.read_csv(cfg.REQUESTS_LOG)
    fb = pd.read_csv(cfg.FEEDBACK_LOG).drop_duplicates("request_id", keep="last")
    df = req.merge(fb[["request_id", "y_true"]], on="request_id", how="inner")
    df["correct"] = (df["prediction"] == df["y_true"]).astype(int)
    df["value"] = np.where(df["correct"] == 1, cfg.COST_CORRECT, cfg.COST_WRONG)
    return df


def variant_metrics(d: pd.DataFrame) -> dict:
    y, p = d["y_true"].to_numpy(), d["prediction"].to_numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=cfg.CLASSES, average="macro", zero_division=0)
    auc = float("nan")
    pcols = [f"p_{c}" for c in cfg.CLASSES]
    if d[pcols].notna().all().all():
        P = d[pcols].to_numpy(float)
        P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-9, None)
        try:
            auc = float(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=cfg.CLASSES))
        except ValueError:
            pass
    return {
        "n": int(len(d)),
        "model_versions": sorted(d["model_version"].astype(str).unique().tolist()),
        "unique_users": int(d["user_id"].nunique()),
        "accuracy": float(accuracy_score(y, p)),
        "precision_macro": float(prec), "recall_macro": float(rec), "f1_macro": float(f1),
        "roc_auc_ovr": auc,
        "confusion_matrix": confusion_matrix(y, p, labels=cfg.CLASSES).tolist(),
        "avg_value_per_request": float(d["value"].mean()),
        "total_value": float(d["value"].sum()),
        "avg_latency_ms": float(d["latency_ms"].mean()),
    }


def chi2_p(table) -> float:
    t = np.asarray(table, dtype=float)
    t = t[:, t.sum(axis=0) > 0]                 # убираем пустые столбцы
    if t.shape[1] < 2 or (t.sum(axis=1) == 0).any():
        return 1.0
    return float(stats.chi2_contingency(t)[1])


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    ca, cb = int(a["correct"].sum()), int(b["correct"].sum())
    p_chi_acc = chi2_p([[ca, len(a) - ca], [cb, len(b) - cb]])
    dist = [[int((d["prediction"] == c).sum()) for c in cfg.CLASSES] for d in (a, b)]
    return {
        "chi2_correct_vs_wrong_p": p_chi_acc,                 # значимо ли различие в доле верных ответов
        "chi2_predicted_class_dist_p": chi2_p(dist),          # различается ли распределение предсказанных классов
        "ttest_correct_p": float(stats.ttest_ind(b["correct"], a["correct"], equal_var=False).pvalue),
        "ttest_value_p": float(stats.ttest_ind(b["value"], a["value"], equal_var=False).pvalue),
    }


def decide(ma: dict, mb: dict, tests: dict) -> tuple:
    if min(ma["n"], mb["n"]) < cfg.MIN_SAMPLES:
        return "INSUFFICIENT_DATA", f"мало данных: нужно >= {cfg.MIN_SAMPLES} ответов на вариант"
    p, diff = tests["chi2_correct_vs_wrong_p"], mb["accuracy"] - ma["accuracy"]
    if p < cfg.ALPHA and diff > 0:
        return "PROMOTE", f"B статистически значимо точнее A (+{diff:.1%}, p={p:.4g} < {cfg.ALPHA})"
    if p < cfg.ALPHA and diff < 0:
        return "REJECT", f"B статистически значимо хуже A ({diff:.1%}, p={p:.4g})"
    return "INCONCLUSIVE", f"различие не значимо (p={p:.4g} >= {cfg.ALPHA}) - продолжайте тест"


def render_md(res: dict) -> str:
    ma, mb, t = res["A"], res["B"], res["tests"]
    rows = [("Запросов с ответом", "n", "{}"), ("Версии модели", "model_versions", "{}"),
            ("Accuracy", "accuracy", "{:.4f}"), ("Precision (macro)", "precision_macro", "{:.4f}"),
            ("Recall (macro)", "recall_macro", "{:.4f}"), ("F1 (macro)", "f1_macro", "{:.4f}"),
            ("ROC-AUC (OvR)", "roc_auc_ovr", "{:.4f}"),
            ("Средний \"доход\" на запрос", "avg_value_per_request", "{:.3f}"),
            ("Суммарный \"доход\"", "total_value", "{:.0f}"),
            ("Уникальных пользователей", "unique_users", "{}"),
            ("Средняя задержка, мс", "avg_latency_ms", "{:.1f}")]
    out = ["# Отчёт A/B-теста", "",
           f"Модель: `{cfg.MODEL_NAME}`. A = Production, B = Staging. Уровень значимости alpha = {cfg.ALPHA}.", "",
           "## Метрики", "", "| Метрика | A (Production) | B (Staging) |", "|---|---|---|"]
    for title, key, fmt in rows:
        out.append(f"| {title} | {fmt.format(ma[key])} | {fmt.format(mb[key])} |")
    out += ["", "## Матрицы ошибок (строки - истина, столбцы - прогноз; классы 0,1,2)", "",
            f"A: `{ma['confusion_matrix']}`", "", f"B: `{mb['confusion_matrix']}`", "",
            "## Статистическая значимость", "", "| Тест | p-value | Значимо (p<alpha) |", "|---|---|---|"]
    names = {"chi2_correct_vs_wrong_p": "Chi-square: доля верных ответов",
             "chi2_predicted_class_dist_p": "Chi-square: распределение предсказанных классов",
             "ttest_correct_p": "T-тест (Welch): средняя корректность",
             "ttest_value_p": "T-тест (Welch): средний доход на запрос"}
    for k, name in names.items():
        out.append(f"| {name} | {t[k]:.4g} | {'да' if t[k] < cfg.ALPHA else 'нет'} |")
    out += ["", "## Вывод", "", f"**Решение: {res['decision']}** - {res['reason']}", ""]
    return "\n".join(out)


def save_confusion_png(ma: dict, mb: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, m) in zip(axes, (("A (Production)", ma), ("B (Staging)", mb))):
        cm = np.array(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("прогноз")
        ax.set_ylabel("истина")
        ax.set_xticks(range(len(cfg.CLASSES)))
        ax.set_yticks(range(len(cfg.CLASSES)))
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    fig.savefig(cfg.REPORTS_DIR / "ab_confusion.png", dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    a = ap.parse_args()

    df = load_joined()
    da, db = df[df["variant"] == "A"], df[df["variant"] == "B"]
    if da.empty or db.empty:
        raise SystemExit("Нужны ответы по обоим вариантам (A и B). Проверьте, что в Staging есть модель.")
    ma, mb = variant_metrics(da), variant_metrics(db)
    tests = compare(da, db)
    decision, reason = decide(ma, mb, tests)
    res = {"A": ma, "B": mb, "tests": tests, "decision": decision, "reason": reason}

    (cfg.REPORTS_DIR / "ab_report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    (cfg.REPORTS_DIR / "ab_report.md").write_text(render_md(res), encoding="utf-8")
    save_confusion_png(ma, mb)
    print(render_md(res))

    if a.promote:
        if decision == "PROMOTE":
            from src.register_model import promote_staging_to_production
            promote_staging_to_production()
            try:
                import requests
                requests.post(f"{cfg.ROUTER_URL}/admin/reload", timeout=60)
                print("Роутер перечитал модели.")
            except Exception as exc:  # noqa: BLE001
                print("Не удалось обновить роутер:", exc)
        else:
            print(f"Перевод в Production НЕ выполнен: решение {decision}.")


if __name__ == "__main__":
    main()
