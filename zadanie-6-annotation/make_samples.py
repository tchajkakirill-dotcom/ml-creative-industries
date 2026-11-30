"""Выборки карточек для ручной разметки. Все карточки берутся только из train.

Запуск:  python make_samples.py pilot     -> labels/pilot_cards.csv    (100 карточек, инструкция 1.0)
         python make_samples.py control   -> labels/control_cards.csv  (60 карточек, инструкция 1.1)
         python make_samples.py audit     -> labels/audit_cards.csv    (50 записей, исключённых правилом 1.1)
         python make_samples.py control2  -> labels/control2_cards.csv (60 карточек, инструкция 1.2)
Существующий файл карточек не перезаписывается (к нему привязана разметка); для повтора отбора — флаг --force.

pilot, control: половина — случайные треки train, половина — «кандидаты» с признаками возможной проблемы,
иначе редкие типы записей почти не попадут в выборку. В пилоте класс «не музыка» встретился один раз,
поэтому в контроле кандидаты делятся поровну: «речь или шум» и «пометки в названии / высокий liveness».
audit: случайные записи train, которые правило 1.1 исключило как «не музыка» (проверка точности исключений).
control2: по 20 записей каждого класса правила 1.2 в перемешанном порядке; класс правила в карточку
не выводится. Карточки всех предыдущих выборок не повторяются.
Popularity в карточку не выводится: разметчик не должен видеть целевую переменную.
"""
import os
import sys

import pandas as pd

from prepare_data import HERE, clean_raw, load_raw, split_of
from record_type import record_type

SEEDS = {"pilot": 101, "control": 202, "audit": 7, "control2": 303}
SPEECH_GENRES = {"comedy", "sleep", "children", "kids"}
CANDIDATE_GENRES = {"comedy", "sleep", "study", "ambient", "new-age", "children", "kids", "show-tunes"}
PREVIOUS = {"pilot": [], "control": ["pilot"], "audit": [], "control2": ["pilot", "control", "audit"]}
COLUMNS = ["card", "track_id", "artists", "track_name", "album_name", "track_genre", "duration_min",
           "speechiness", "instrumentalness", "liveness", "stratum"]


def candidates(df):
    has_tag = df["track_name"].str.contains(r" - |\(|\[", regex=True)
    return (df["track_genre"].isin(CANDIDATE_GENRES) | (df["speechiness"] > 0.33) | (df["liveness"] > 0.8)
            | (df["duration_ms"] > 600_000) | has_tag)


def rule_labels(df, version):
    cols = ["track_name", "album_name", "artists", "track_genre", "speechiness"]
    return pd.Series([record_type(r, version) for r in df[cols].to_dict("records")], index=df.index)


def draw(kind, train):
    seed = SEEDS[kind]
    if kind == "pilot":
        rand = train.sample(50, random_state=seed)
        pool = train[~train["track_id"].isin(rand["track_id"])]
        cand = pool[candidates(pool)].sample(50, random_state=seed)
        return pd.concat([rand.assign(stratum="случайная"), cand.assign(stratum="кандидат")])
    if kind == "control":
        rand = train.sample(30, random_state=seed)
        pool = train[~train["track_id"].isin(rand["track_id"])]
        speech = pool["track_genre"].isin(SPEECH_GENRES) | (pool["speechiness"] > 0.33)
        c1 = pool[speech].sample(15, random_state=seed)
        c2 = pool[~speech & candidates(pool)].sample(15, random_state=seed)
        return pd.concat([rand.assign(stratum="случайная"), c1.assign(stratum="кандидат"),
                          c2.assign(stratum="кандидат")])
    if kind == "audit":
        excluded = train[rule_labels(train, "1.1") == "не музыка"]
        return excluded.sample(50, random_state=seed).assign(stratum="исключено правилом 1.1")
    if kind == "control2":
        lab = rule_labels(train, "1.2-draw")  # правило 1.2 на момент отбора, см. record_type_v1_2_draw
        parts = [train[lab == c].sample(20, random_state=seed) for c in ("песня", "версия", "не музыка")]
        return pd.concat(parts).assign(stratum="")  # класс правила не показывается разметчику
    raise ValueError(kind)


def main(kind, force=False):
    path = os.path.join(HERE, "labels", f"{kind}_cards.csv")
    if os.path.exists(path) and not force:
        print(f"{path} уже есть, к нему привязана разметка. Для пересоздания запустите с флагом --force")
        return
    clean, _ = clean_raw(load_raw())
    train = clean[clean["primary_artist"].map(split_of) == "train"].sort_values("track_id")
    used = set()
    for prev in PREVIOUS[kind]:
        used |= set(pd.read_csv(os.path.join(HERE, "labels", f"{prev}_cards.csv"))["track_id"])
    train = train[~train["track_id"].isin(used)]
    cards = draw(kind, train)
    if kind != "audit":  # перемешать, чтобы слой не был виден по порядку
        cards = cards.sample(frac=1, random_state=SEEDS[kind])
    cards = cards.reset_index(drop=True)
    prefix = {"pilot": "P", "control": "C", "audit": "A", "control2": "K"}[kind]
    cards.insert(0, "card", [f"{prefix}{i + 1:03d}" for i in range(len(cards))])
    cards["duration_min"] = (cards["duration_ms"] / 60000).round(1)
    cards[COLUMNS].to_csv(path, index=False, lineterminator="\n")
    print(f"{path}: {len(cards)} карточек")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--force"]
    main(args[0] if args else "pilot", force="--force" in sys.argv)
