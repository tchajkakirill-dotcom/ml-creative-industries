"""Аудит набора Spotify Tracks Dataset: очистка raw -> clean, групповой split и проверка пересечений.

Запуск:  python data_audit.py
Если файла dataset.csv нет рядом со скриптом, он скачивается с Hugging Face.
Результат: сводка в консоли и файл split_assignment.csv (track_id -> split).
"""
import os
import urllib.request

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
RAW = "dataset.csv"
SEED = 42
HIT_THRESHOLD = 50  # черновой порог «хита», см. split_and_plan.md

if not os.path.exists(RAW):
    print("Скачиваю", URL)
    urllib.request.urlretrieve(URL, RAW)

raw = pd.read_csv(RAW).drop(columns=["Unnamed: 0"])
print("=== RAW ===")
print("Строк:", len(raw))
print("Уникальных track_id:", raw["track_id"].nunique())
print("Жанров:", raw["track_genre"].nunique(),
      "| строк на жанр: от", raw["track_genre"].value_counts().min(), "до", raw["track_genre"].value_counts().max())

# --- Очистка: порядок проверок зафиксирован, чтобы причина исключения была однозначной ---
log = []
df = raw.copy()

step = df[["artists", "track_name"]].isna().any(axis=1)
log.append(("1. Нет обязательных полей (artists / track_name)", int(step.sum())))
df = df[~step]

step = (df["duration_ms"] <= 0) | (df["tempo"] <= 0) | (df["time_signature"] <= 0)
log.append(("2. Технически некорректные значения (duration/tempo/time_signature = 0)", int(step.sum())))
df = df[~step]

step = df.duplicated()
log.append(("3. Полные дубликаты строк", int(step.sum())))
df = df[~step]

# 4. Один трек в нескольких жанрах -> одна запись на track_id.
genres_per_track = df.groupby("track_id")["track_genre"].nunique()
pop_variants = df.groupby("track_id")["popularity"].nunique()
before = len(df)
agg = {c: "first" for c in df.columns if c not in ("track_id", "popularity", "track_genre")}
agg["popularity"] = "median"
agg["track_genre"] = "first"
clean = df.groupby("track_id", as_index=False).agg(agg)
clean["n_genres"] = clean["track_id"].map(genres_per_track)
log.append(("4. Повторы track_id в разных жанрах (объединены в одну запись)", before - len(clean)))

print("\n=== ОЧИСТКА (raw -> clean) ===")
for reason, n in log:
    print(f"{reason}: {n}")
print("Треков с разной popularity в разных строках (взята медиана):", int((pop_variants > 1).sum()))
print("Строк в clean:", len(clean))

# --- Сегменты и пограничные случаи ---
clean["primary_artist"] = clean["artists"].str.split(";").str[0].str.strip()
print("\n=== СОСТАВ CLEAN ===")
print("Уникальных основных исполнителей:", clean["primary_artist"].nunique())
top_share = clean["primary_artist"].value_counts().head(10).sum() / len(clean)
print(f"Доля треков у 10 самых частых исполнителей: {top_share:.1%}")
print(f"popularity = 0: {(clean['popularity'] == 0).sum()} ({(clean['popularity'] == 0).mean():.1%})")
print(f"Доля «хитов» (popularity >= {HIT_THRESHOLD}): {(clean['popularity'] >= HIT_THRESHOLD).mean():.1%}")
print(f"explicit: {clean['explicit'].mean():.1%}")
print(f"Треков, встречавшихся в нескольких жанрах: {(clean['n_genres'] > 1).sum()}")
same_song = clean.duplicated(["track_name", "artists"], keep=False)
print("Записей-версий одной песни (одинаковые название и исполнители, разный track_id):", int(same_song.sum()))

# --- Групповой split по основному исполнителю: 70 / 15 / 15 ---
gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
train_idx, rest_idx = next(gss.split(clean, groups=clean["primary_artist"]))
rest = clean.iloc[rest_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
val_rel, test_rel = next(gss2.split(rest, groups=rest["primary_artist"]))

clean["split"] = "train"
clean.loc[rest.index[val_rel], "split"] = "validation"
clean.loc[rest.index[test_rel], "split"] = "test"

print("\n=== SPLIT ===")
for s in ("train", "validation", "test"):
    part = clean[clean["split"] == s]
    print(f"{s:<10} треков: {len(part):>6} ({len(part) / len(clean):.1%}) | исполнителей: "
          f"{part['primary_artist'].nunique():>5} | доля хитов: {(part['popularity'] >= HIT_THRESHOLD).mean():.1%}")

# --- Тест пересечений ---
print("\n=== ТЕСТ ПЕРЕСЕЧЕНИЙ ===")
keys = {
    "track_id": clean["track_id"],
    "основной исполнитель": clean["primary_artist"],
    "песня (название + исполнители)": clean["track_name"] + " | " + clean["artists"],
}
ok = True
pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
for name, key in keys.items():
    sets = {s: set(key[clean["split"] == s]) for s in ("train", "validation", "test")}
    inter = {f"{a}-{b}": len(sets[a] & sets[b]) for a, b in pairs}
    ok &= all(v == 0 for v in inter.values())
    print(f"{name}: {inter}")

# Остаточный риск: соисполнители (второй, третий артист) могут оказаться в разных выборках.
all_artists = clean["artists"].str.split(";").apply(lambda xs: {x.strip() for x in xs})
split_artists = {s: set().union(*all_artists[clean["split"] == s]) for s in ("train", "validation", "test")}
shared_any = len(split_artists["train"] & split_artists["test"])
print(f"Остаточный риск: исполнителей, которые встречаются и в train, и в test как соисполнители: {shared_any}")
print("Пересечений по track_id, основному исполнителю и песне нет:", ok)

clean[["track_id", "primary_artist", "split"]].to_csv("split_assignment.csv", index=False)
print("\nСохранено: split_assignment.csv")
