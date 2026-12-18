"""Обучение минимальной модели прогноза популярности трека (задание 1).

Запуск из папки zadanie-1-plan:  python train_model.py
Если рядом нет dataset.csv, он скачивается с Hugging Face (~20 МБ).
Результат: model/model.joblib и model/metrics.json.

Очистка та же, что в задании 4: убираем строки без исполнителя или названия,
нулевую длительность/темп, полные дубликаты, а повторы одного track_id
в разных жанрах сводим в одну запись (популярность — медиана).
Деление на обучение и тест — по исполнителю (80/20), чтобы песни одного
артиста не попадали в обе части сразу.
"""
import json
import os
import urllib.request

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
RAW = os.path.join(HERE, "dataset.csv")
MODEL_DIR = os.path.join(HERE, "model")
SEED = 42

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
FEATURES = AUDIO + ["explicit", "track_genre"]


def load_clean():
    if not os.path.exists(RAW):
        print("Скачиваю", URL)
        urllib.request.urlretrieve(URL, RAW)
    df = pd.read_csv(RAW).drop(columns=["Unnamed: 0"])
    df = df[~df[["artists", "track_name"]].isna().any(axis=1)]
    df = df[(df["duration_ms"] > 0) & (df["tempo"] > 0) & (df["time_signature"] > 0)]
    df = df[~df.duplicated()]
    agg = {c: "first" for c in df.columns if c not in ("track_id", "popularity")}
    agg["popularity"] = "median"
    df = df.groupby("track_id", as_index=False).agg(agg)
    df["explicit"] = df["explicit"].astype(int)
    df["main_artist"] = df["artists"].str.split(";").str[0]
    return df


def make_model(features):
    cat = [f for f in features if f == "track_genre"]
    prep = ColumnTransformer(
        [("genre", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)],
        remainder="passthrough", verbose_feature_names_out=False)
    reg = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=300, learning_rate=0.1,
        categorical_features=[0] if cat else None, random_state=SEED)
    return Pipeline([("prep", prep), ("reg", reg)])


def evaluate(name, y_true, y_pred):
    return {"name": name,
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
            "r2": round(float(r2_score(y_true, y_pred)), 3)}


def main():
    df = load_clean()
    print("Треков после очистки:", len(df))
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(split.split(df, groups=df["main_artist"]))
    train, test = df.iloc[tr_idx], df.iloc[te_idx]
    print("Обучение:", len(train), "| тест:", len(test))

    y_tr, y_te = train["popularity"], test["popularity"]
    results = []

    # Базовый прогноз: медиана популярности обучающей части (под MAE медиана честнее среднего).
    base = float(np.median(y_tr))
    results.append(evaluate("базовый прогноз (медиана)", y_te, np.full(len(y_te), base)))

    # Только два признака — то, что пользователь обязан ввести.
    two = make_model(["danceability", "energy"])
    two.fit(train[["danceability", "energy"]], y_tr)
    results.append(evaluate("только danceability и energy", y_te, two.predict(test[["danceability", "energy"]])))

    # Два признака + жанр: сколько даёт сам жанр.
    dg = ["danceability", "energy", "track_genre"]
    two_g = make_model(dg)
    two_g.fit(train[dg], y_tr)
    results.append(evaluate("danceability, energy и жанр", y_te, two_g.predict(test[dg])))

    # Рабочая модель: все аудиохарактеристики + explicit + жанр.
    full = make_model(FEATURES)
    full.fit(train[FEATURES], y_tr)
    pred = np.clip(full.predict(test[FEATURES]), 0, 100)
    results.append(evaluate("все аудиохарактеристики + жанр (в приложении)", y_te, pred))

    for r in results:
        print(f"{r['name']:<48} MAE {r['mae']:>6}   R² {r['r2']:>6}")

    full_res = results[-1]
    gain = 1 - full_res["mae"] / results[0]["mae"]
    print(f"Модель лучше базового прогноза по MAE на {gain:.1%}")

    defaults = {f: float(train[f].median()) for f in AUDIO}
    defaults["explicit"] = 0
    ranges = {f: [float(train[f].quantile(0.01)), float(train[f].quantile(0.99))] for f in AUDIO}
    genres = sorted(df["track_genre"].unique().tolist())
    share_hits = float((df["popularity"] >= 50).mean())
    share_zero = float((df["popularity"] == 0).mean())
    print(f"Доля треков с популярностью >= 50: {share_hits:.1%}, равной 0: {share_zero:.1%}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(full, os.path.join(MODEL_DIR, "model.joblib"))
    meta = {"features": FEATURES, "defaults": defaults, "ranges": ranges, "genres": genres,
            "baseline": base, "results": results, "share_popularity_ge_50": round(share_hits, 3),
            "share_popularity_0": round(share_zero, 3), "gain_vs_baseline": round(gain, 3),
            "rows": {"clean": len(df), "train": len(train), "test": len(test)},
            "sklearn_version": sklearn.__version__, "seed": SEED, "data_url": URL}
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("Сохранено: model/model.joblib, model/metrics.json")


if __name__ == "__main__":
    main()
