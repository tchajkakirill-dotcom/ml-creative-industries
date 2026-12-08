"""Диапазоны аудиопризнаков в train набора 1.1 — для проверки ввода в alpha (шаг 1 схемы).

Запуск из папки задания:  python feature_ranges.py  ->  results/feature_ranges.csv
Значения не округляются: в model.json alpha должны попасть точные границы, иначе крайние треки train
не прошли бы собственную проверку.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-6-annotation"))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-7-baseline"))

import baseline as b  # noqa: E402


def run():
    train, _ = b.load_data()
    feats = [f for f in b.SETTINGS["audio_features"] if f != "explicit"]
    table = train[feats].agg(["min", "max"]).T.rename_axis("признак").reset_index()
    table.columns = ["признак", "минимум в train", "максимум в train"]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    table.to_csv(os.path.join(HERE, "results", "feature_ranges.csv"), index=False, lineterminator="\n")
    print(table.to_string(index=False))
    print("жанров в train:", train["track_genre"].nunique())


if __name__ == "__main__":
    run()
