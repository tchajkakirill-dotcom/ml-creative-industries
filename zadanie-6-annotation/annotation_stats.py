"""Статистика разметки и согласие ручной метки с автоматическим правилом.

Запуск (результат печатается и сохраняется в results/agreement_<выборка>_rule<версия>.txt):
  python annotation_stats.py pilot 1.0          пилот: метки по инструкции 1.0 против правила 1.0
  python annotation_stats.py control 1.1        контроль 1: метки по инструкции 1.1 против правила 1.1
  python annotation_stats.py audit 1.1          аудит: точность исключений правила 1.1
  python annotation_stats.py control2 1.2       контроль 2: метки по инструкции 1.2 против правила 1.2
  python annotation_stats.py pilot_final 1.2    итоговые метки пилота против правила 1.2 (не проверка:
                                                правило исправлялось по этим карточкам)
"""
import os
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from prepare_data import HERE
from record_type import record_type

CLASSES = ["песня", "версия", "не музыка"]
LABEL_FILES = {"pilot": ("pilot", "pilot_labels_v1.0.csv", "label"),
               "control": ("control", "control_labels_v1.1.csv", "label"),
               "audit": ("audit", "audit_labels_v1.1.csv", "label"),
               "control2": ("control2", "control2_labels_v1.2.csv", "label"),
               "pilot_final": ("pilot", "pilot_labels_final.csv", "final_label")}


def main(kind, version):
    cards_name, labels_name, col = LABEL_FILES[kind]
    cards = pd.read_csv(os.path.join(HERE, "labels", f"{cards_name}_cards.csv"))
    labels = pd.read_csv(os.path.join(HERE, "labels", labels_name))
    df = cards.merge(labels, on=["card", "track_id"], validate="one_to_one")
    assert len(df) == len(cards) == len(labels)
    df["manual"] = df[col]
    df["rule"] = [record_type(r, version) for r in df.to_dict("records")]
    df["stratum"] = df["stratum"].astype("string").fillna("")
    strata = [s for s in df["stratum"].unique() if s]

    lines = [f"Выборка: {kind} ({labels_name}), карточек: {len(df)}; правило версии {version}", ""]
    lines.append("Распределение ручных меток" + (" (всего / " + " / ".join(strata) + ")" if strata else "") + ":")
    for lab in CLASSES + ["спорный"]:
        m = df["manual"] == lab
        by = " / ".join(str((m & (df["stratum"] == s)).sum()) for s in strata)
        lines.append(f"  {lab:<10} {m.sum():>3}" + (f" / {by}" if strata else ""))
    if "confidence" in df:
        lines.append("Уверенность разметчика: " + ", ".join(f"{k} — {v}" for k, v in df["confidence"].value_counts().items()))
    lines.append("")

    sure = df[df["manual"] != "спорный"]
    agree = sure["manual"] == sure["rule"]
    lines.append(f"Спорных (не сравниваются, у правила нет такого класса): {len(df) - len(sure)}")
    lines.append(f"Совпадений ручной метки и правила: {agree.sum()} из {len(sure)} = {agree.mean():.4f}")
    if sure["rule"].nunique() > 1:
        po = agree.mean()
        pe = sum((sure["manual"] == c).mean() * (sure["rule"] == c).mean() for c in CLASSES)
        kappa = cohen_kappa_score(sure["manual"], sure["rule"], labels=CLASSES)
        lines.append(f"Ожидаемое случайное согласие: {pe:.4f}; каппа Коэна: {kappa:.4f} "
                     f"(проверка по формуле: {(po - pe) / (1 - pe):.4f})")
    for st in strata:
        part = sure[sure["stratum"] == st]
        lines.append(f"  слой «{st}»: {(part['manual'] == part['rule']).sum()} из {len(part)} = "
                     f"{(part['manual'] == part['rule']).mean():.4f}")
    lines.append("")
    lines.append("Точность правила по его классам (доля верных среди записей, которым правило дало класс):")
    for c in CLASSES:
        part = sure[sure["rule"] == c]
        if len(part):
            lines.append(f"  {c:<10} {(part['manual'] == c).sum()} из {len(part)} = {(part['manual'] == c).mean():.4f}")
    lines.append("")
    cm = pd.crosstab(sure["manual"], sure["rule"], rownames=["ручная"], colnames=["правило"]) \
        .reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    lines.append("Матрица (строки — ручная метка, столбцы — правило):")
    lines.append(cm.to_string())
    lines.append("")
    lines.append("Расхождения:")
    for r in df[df["manual"] != df["rule"]].itertuples():
        lines.append(f"  {r.card} | {r.artists} — {r.track_name} | {r.track_genre} | ручная: {r.manual} | правило: {r.rule}")

    text = "\n".join(lines)
    print(text)
    path = os.path.join(HERE, "results", f"agreement_{kind}_rule{version}.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
