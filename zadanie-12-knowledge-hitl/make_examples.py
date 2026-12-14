"""Строки набора 1.1 для сценария задания 12 -> examples/hitl_tracks.json и examples/hitl_popularity.csv.

Нужен набор из задания 6 (zadanie-6-annotation/data, в git его нет) и pandas. Модулю и сценарию pandas не нужен:
они читают уже готовый hitl_tracks.json.

drake  — 5 треков Drake из validation, жанр в наборе hip-hop. В сценарии музыкант пишет жанр по-своему: «rap»;
dababy — 4 трека DaBaby из validation, тоже hip-hop. В сценарии жанр написан по-русски: «хип-хоп»;
kato   — 3 трека Kato про Pokémon из train (жанр anime). Один из них, «Pokémon Theme Lofi», — карточка K011 из
         контрольной разметки задания 6: правило 1.2 считает его песней, а при разметке это версия (Lofi-переработка
         темы). Это расхождение правила и человека записано в журнале споров задания 6.
hitl_popularity.csv — популярность и hit (popularity >= 50, как в задании 7) этих треков. Модулю она не
         передаётся, это справка, чтобы сверить метки из примеров с тем, что было на самом деле.
Строки из train здесь только вход для примера, на них ничего не оценивается. test не используется.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-7-baseline"))
import baseline as b  # noqa: E402
import pandas as pd  # noqa: E402

COLUMNS = ["track_id", "artists", "track_name", "album_name", "track_genre"] + b.SETTINGS["audio_features"]


def records(df):
    return json.loads(df.sort_values("track_id")[COLUMNS].to_json(orient="records", force_ascii=False))


def main():
    train, valid = b.load_data()
    drake = valid[valid["primary_artist"] == "Drake"]
    dababy = valid[valid["primary_artist"] == "DaBaby"]
    kato = train[(train["artists"] == "Kato") & train["track_name"].str.contains("Pokémon", regex=False)]
    assert len(drake) == 5 and len(dababy) == 4 and len(kato) == 3
    assert "59dMMxNmcPXPKa4S0vYi1j" in set(kato["track_id"])  # K011
    out = {"drake": records(drake), "dababy": records(dababy), "kato": records(kato)}
    pop = pd.concat([drake, dababy, kato]).sort_values(["primary_artist", "track_id"])
    pop[["track_id", "artists", "track_name", "album_name", "split", "popularity", "hit"]].to_csv(
        os.path.join(HERE, "examples", "hitl_popularity.csv"), index=False, lineterminator="\n")
    with open(os.path.join(HERE, "examples", "hitl_tracks.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
