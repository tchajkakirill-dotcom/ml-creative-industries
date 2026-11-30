"""Воспроизводимая подготовка набора Spotify Tracks, версия 1.1 (правило типа записи 1.2).

Запуск из папки задания:  python prepare_data.py
Если файла data/dataset.csv нет, он скачивается с Hugging Face.

Порядок (не меняется):
  1. Очистка raw -> clean (правила версии 1.0, задание 4).
  2. Тип записи по правилу (record_type.py) и исключение записей «не музыка».
  3. Назначение выборок по хешу основного исполнителя (не зависит от того, какие строки исключены).
  4. Целевая метка «хит» (popularity >= 50).
  5. Параметры предобработки (медианы, средние, стандартные отклонения) — только по train.
Результат: data/spotify_tracks_v1.1.csv, results/dataset_version.json, results/preprocess_params.json,
results/exclusions_v1.1.csv.
"""
import hashlib
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from record_type import record_type

URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "dataset.csv")
OUT = os.path.join(HERE, "data", "spotify_tracks_v1.1.csv")
RESULTS = os.path.join(HERE, "results")

RAW_SHA256 = "b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd"  # файл, с которым работал проект
DATASET_VERSION = "1.1"
RULE_VERSION = "1.2"
HIT_THRESHOLD = 50  # порог из задания 4; окончательный порог выбирается на validation в задании 7
SPLIT_SALT = "spotify-v1"  # соль хеша; смена соли = новая версия split
SPLIT_BOUNDS = (70, 85)  # 0–69 -> train, 70–84 -> validation, 85–99 -> test

# Признаки модели фиксируются до выбора модели. Не входят: номер строки и n_genres (proxy, задание 5),
# popularity (из неё строится метка), текстовые поля, record_type (только для аудита).
NUMERIC_FEATURES = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
                    "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "time_signature"]
BINARY_FEATURES = ["explicit"]
CATEGORICAL_FEATURES = ["track_genre"]  # использовать ли жанр, решается на validation в задании 7
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
FORBIDDEN = {"Unnamed: 0", "n_genres", "popularity", "hit", "track_id", "artists", "album_name", "track_name",
             "primary_artist", "record_type", "split"}


def load_raw(path=RAW):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Скачиваю", URL)
        urllib.request.urlretrieve(URL, path)
    if path == RAW and sha256_file(path) != RAW_SHA256:
        print("ВНИМАНИЕ: исходный файл отличается от версии, с которой работал проект; числа могут не совпасть")
    return pd.read_csv(path)


def clean_raw(raw):
    """raw -> clean: одна запись на track_id. Возвращает (clean, журнал шагов)."""
    df = raw.drop(columns=["Unnamed: 0"], errors="ignore")
    log = []
    bad = df[["artists", "track_name"]].isna().any(axis=1)
    log.append(("нет обязательных полей", int(bad.sum())))
    df = df[~bad]
    bad = (df["duration_ms"] <= 0) | (df["tempo"] <= 0) | (df["time_signature"] <= 0)
    log.append(("технически некорректные значения", int(bad.sum())))
    df = df[~bad]
    bad = df.duplicated()
    log.append(("полный дубликат строки", int(bad.sum())))
    df = df[~bad]
    genres = df.groupby("track_id")["track_genre"].nunique()
    agg = {c: "first" for c in df.columns if c not in ("track_id", "popularity")}
    agg["popularity"] = "median"
    before = len(df)
    clean = df.groupby("track_id", as_index=False).agg(agg)
    clean["n_genres"] = clean["track_id"].map(genres)
    log.append(("повтор track_id в другом жанре (объединён)", before - len(clean)))
    clean["primary_artist"] = clean["artists"].str.split(";").str[0].str.strip()
    return clean, log


def split_of(primary_artist):
    """Выборка определяется только именем основного исполнителя."""
    h = int(hashlib.sha256(f"{SPLIT_SALT}|{primary_artist}".encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < SPLIT_BOUNDS[0] else ("validation" if h < SPLIT_BOUNDS[1] else "test")


def add_record_type(df, version=RULE_VERSION):
    df = df.copy()
    df["record_type"] = [record_type(r, version) for r in df[["track_name", "album_name", "artists", "track_genre", "speechiness"]]
                         .to_dict("records")]
    return df


def fit_params(train):
    """Параметры предобработки, вычисленные только по train."""
    x = train[NUMERIC_FEATURES + BINARY_FEATURES].astype(float)
    return {
        "fitted_on": "train",
        "n_rows": int(len(train)),
        "median": {c: float(x[c].median()) for c in x.columns},
        "mean": {c: float(x[c].mean()) for c in x.columns},
        "std": {c: float(x[c].std(ddof=0)) for c in x.columns},
        "genres": sorted(train["track_genre"].unique().tolist()),
    }


def transform(df, params):
    """Заполнение пропусков медианой train и стандартизация средним/стандартным отклонением train."""
    out = df[NUMERIC_FEATURES + BINARY_FEATURES].astype(float).copy()
    for c in out.columns:
        out[c] = (out[c].fillna(params["median"][c]) - params["mean"][c]) / (params["std"][c] or 1.0)
    return out


def prepare(raw):
    """Полный пайплайн без записи на диск. Возвращает (данные модели, исключённые, журнал, параметры)."""
    clean, log = clean_raw(raw)
    clean = add_record_type(clean)
    excluded = clean[clean["record_type"] == "не музыка"]
    log.append(("тип записи «не музыка» (правило " + RULE_VERSION + ")", len(excluded)))
    data = clean[clean["record_type"] != "не музыка"].copy()
    data["split"] = data["primary_artist"].map(split_of)
    data["hit"] = (data["popularity"] >= HIT_THRESHOLD).astype(int)
    data = data.sort_values("track_id").reset_index(drop=True)
    params = fit_params(data[data["split"] == "train"])
    return data, excluded, log, params


def overlaps(data):
    keys = {
        "track_id": data["track_id"],
        "primary_artist": data["primary_artist"],
        "song": data["track_name"] + " | " + data["artists"],
    }
    res = {}
    for name, key in keys.items():
        sets = {s: set(key[data["split"] == s]) for s in ("train", "validation", "test")}
        res[name] = {f"{a}-{b}": len(sets[a] & sets[b])
                     for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    return res


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    raw = load_raw()
    data, excluded, log, params = prepare(raw)

    print(f"raw: {len(raw)} строк")
    for reason, n in log:
        print(f"  исключено / объединено — {reason}: {n}")
    print(f"Итог (версия {DATASET_VERSION}): {len(data)} треков")

    cols = ["track_id", "artists", "primary_artist", "album_name", "track_name", "popularity", "hit",
            "record_type", "split", "n_genres"] + NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
    data[cols].to_csv(OUT, index=False, lineterminator="\n")

    os.makedirs(RESULTS, exist_ok=True)
    excluded[["track_id", "artists", "track_name", "track_genre", "speechiness"]].assign(
        reason=f"тип записи «не музыка» (правило {RULE_VERSION})").sort_values("track_id").to_csv(
        os.path.join(RESULTS, "exclusions_v1.1.csv"), index=False, lineterminator="\n")
    with open(os.path.join(RESULTS, "preprocess_params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

    splits = {}
    for s in ("train", "validation", "test"):
        part = data[data["split"] == s]
        splits[s] = {
            "tracks": int(len(part)),
            "share": round(len(part) / len(data), 4),
            "primary_artists": int(part["primary_artist"].nunique()),
            "hit_share": round(float(part["hit"].mean()), 4),
            "popularity_zero_share": round(float((part["popularity"] == 0).mean()), 4),
            "record_type": {k: int(v) for k, v in part["record_type"].value_counts().items()},
        }
        print(f"{s:<10} треков {len(part):>6} ({len(part) / len(data):.1%}) | исполнителей "
              f"{part['primary_artist'].nunique():>5} | хитов {part['hit'].mean():.1%} | "
              f"версий {(part['record_type'] == 'версия').mean():.1%}")
    ov = overlaps(data)
    print("Пересечения между выборками:", ov)
    assert all(v == 0 for d in ov.values() for v in d.values()), "есть пересечения между выборками"
    # Остаточный риск: соисполнители (второй, третий артист) могут оказаться в разных выборках
    names = data["artists"].str.split(";").apply(lambda xs: {x.strip() for x in xs})
    by_split = {s: set().union(*names[data["split"] == s]) for s in ("train", "test")}
    co_artists = len(by_split["train"] & by_split["test"])
    print("Исполнителей, которые есть и в train, и в test (как соисполнители):", co_artists)

    manifest = {
        "dataset": "Spotify Tracks Dataset (maharshipandya), подготовленная версия",
        "version": DATASET_VERSION,
        "source_url": URL,
        "raw_sha256": sha256_file(RAW),
        "raw_rows": int(len(raw)),
        "steps": [{"step": r, "rows": int(n)} for r, n in log],
        "rows": int(len(data)),
        "record_type_rule": RULE_VERSION,
        "split": {"method": "sha256(соль|основной исполнитель) mod 100", "salt": SPLIT_SALT,
                  "bounds": "train < 70 <= validation < 85 <= test"},
        "splits": splits,
        "overlaps": ov,
        "co_artists_train_and_test": co_artists,
        "target": f"hit = popularity >= {HIT_THRESHOLD}",
        "features": FEATURES,
        "output_file": os.path.basename(OUT),
        "output_sha256": sha256_file(OUT),
    }
    with open(os.path.join(RESULTS, "dataset_version.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("Контрольная сумма результата (sha256):", manifest["output_sha256"])


if __name__ == "__main__":
    main()
