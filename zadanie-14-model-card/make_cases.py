"""Строки набора 1.1 для проверки ограничений -> cases/limitation_tracks.json.

Нужен набор из задания 6 (zadanie-6-annotation/data, в git его нет) и pandas. Для самой проверки
(check_limitations.py) они не нужны: она читает уже готовый limitation_tracks.json.

Откуда строки (по track_id, чтобы выбор нельзя было подогнать):
trolls      — «Trolls - Teil 1», аудиоспектакль. В задании 6 я нашёл его среди записей, которые правило 1.2
              вернуло в набор, хотя это речь (annotation_results.md, раздел про 84 записи). Из train.
skit        — «That's How It Is - Skit» с альбома Coolio, speechiness 0,891, жанр funk. Тот же вид записи
              (скит). Из train.
linkin      — два трека Linkin Park из validation, пример M1 из задания 8 (error_taxonomy.md): IN MY REMAINS
              (popularity 63) и The Catalyst (36). Жанр alternative, внутри него ROC-AUC C3 0,29.
lund        — Lund — Broken: альбомная версия (72) и копия со сборника «Halloween & Alternative» (0).
              Пример D1 из задания 8. Validation.
gulabi      — «Gulabi - Lofi» (popularity 36), пример A1 из задания 8: Lofi-переработка, правило считает песней.
              Validation.
rain        — «The Sound of Rain» BigRicePiano, фортепианная пьеса. В задании 6 правило 1.1 ошибочно
              исключало её из-за слов «sound of rain»; в 1.2 это исправлено для музыкальных жанров.
              В наборе 1.1 она есть (жанр anime). Из train.
popularity  — справка для сверки, модулю не передаётся. test не используется.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-7-baseline"))
import baseline as b  # noqa: E402
import pandas as pd  # noqa: E402

DATA = os.path.join(HERE, "..", "zadanie-6-annotation", "data", "spotify_tracks_v1.1.csv")
COLUMNS = ["track_id", "artists", "track_name", "album_name", "track_genre"] + b.SETTINGS["audio_features"]
IDS = {
    "trolls": ["1nTiYRrxEJslA2OMp2Ytzc"],
    "skit": ["22NJuIC2JVHSOmT6c6IKaO"],
    "linkin": ["00KfIFi2TpAaQGPbRbFbKJ", "6mQD0vGdFrQMeTADOSIEwx"],
    "lund": ["4W8sUeokQKfHt1uTXp0Jq0", "7MKJYsiMCzQNmWaObPO4bQ"],
    "gulabi": ["0i20Mg4mcYjPfk3E3upbvs"],
    "rain": ["0JdUloeK9xqiorsQPsvugp"],
}


def main():
    df = pd.read_csv(DATA)
    out, popularity = {}, []
    for name, ids in IDS.items():
        rows = df[df["track_id"].isin(ids)].drop_duplicates("track_id")
        assert len(rows) == len(ids), name
        assert not rows["split"].eq("test").any(), name
        rows = rows.set_index("track_id").loc[ids].reset_index()  # порядок как в IDS
        out[name] = json.loads(rows[COLUMNS].to_json(orient="records", force_ascii=False))
        for _, r in rows.iterrows():
            popularity.append({"case": name, "track_id": r["track_id"], "track_name": r["track_name"],
                               "album_name": r["album_name"], "split": r["split"],
                               "popularity": float(r["popularity"]), "record_type_1_1": r["record_type"]})
    out["popularity"] = popularity
    os.makedirs(os.path.join(HERE, "cases"), exist_ok=True)
    with open(os.path.join(HERE, "cases", "limitation_tracks.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
