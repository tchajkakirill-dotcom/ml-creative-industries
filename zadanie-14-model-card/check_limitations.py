"""Проверка известных ограничений на той же системе, что в задании 13.

Запуск из папки zadanie-14-model-card:
  python check_limitations.py            таблица в консоль и results/limitation_examples.json

Каждый случай — конкретный вход, который отправляется в alpha (AlphaRanker из zadanie-13-alpha, внутри него модуль
задания 12 с моделью C3 1.0, словарём 1.0 и правилом 1.2). Для каждого записано, что сделала бы система без этого
ограничения, и что она сделала на самом деле. Поле confirmed = True значит, что ограничение на этом входе
наблюдается. Если когда-нибудь станет False, значит поведение изменилось, и паспорт надо перечитать.
Поле input: «строка набора» — строка набора 1.1 как есть; «изменённая строка» — я поменял в ней жанр или признаки,
что именно, написано в sent.

Сегменты по жанрам (genre_segments) не пересчитываются, а читаются из результатов задания 8
(zadanie-8-metrics/results), там они измерены на всём validation.

Нужна только стандартная библиотека. Журналы alpha пишутся во временную папку и удаляются.
"""
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = os.path.join(HERE, "..", "zadanie-13-alpha")
TASK8 = os.path.join(HERE, "..", "zadanie-8-metrics", "results")
sys.path.insert(0, ALPHA)

from alpha.server import AlphaRanker, alpha_config  # noqa: E402
from ranker.core import resolve  # noqa: E402  (модуль задания 12, путь добавил alpha.server)

CASES_FILE = os.path.join(HERE, "cases", "limitation_tracks.json")
OUT = os.path.join(HERE, "results", "limitation_examples.json")
CARD_FIELDS = ["row_id", "track_name", "genre_input", "genre_used", "genre_source", "record_type", "score",
               "potential_hit", "rank_in_genre", "version_of_row"]


def load_cases():
    with open(CASES_FILE, encoding="utf-8") as f:
        data = json.load(f)
    tracks = {k: [{f: v for f, v in r.items() if f != "track_id"} for r in rows]
              for k, rows in data.items() if k != "popularity"}
    return tracks, data["popularity"]


def short(body):
    """Только то, что нужно для вывода: без request_id и времени, чтобы файл не менялся от запуска к запуску."""
    if "error" in body:
        return {"error": body["error"]}
    out = {"status": body["status"], "outcome": body["outcome"],
           "results": [{k: c.get(k) for k in CARD_FIELDS} for c in body["results"]],
           "rejected": [{"row_id": r["row_id"], "reason": r["reason"],
                         "errors": [e["code"] for e in r.get("errors", [])]} for r in body["rejected"]],
           "warnings": [w["code"] for w in body["warnings"]]}
    for c in out["results"]:
        if c["score"] is not None:
            c["score"] = round(c["score"], 4)
    return out


def card(body, name):
    return next(c for c in body["results"] if c["track_name"] == name)


def run_cases(runtime):
    tracks, popularity = load_cases()
    pop = {(p["case"], p["album_name"]): p["popularity"] for p in popularity}
    ranker = AlphaRanker(alpha_config(runtime=runtime))
    failed = AlphaRanker(alpha_config(runtime=runtime), simulate_failure=True)

    def rank(rows, source="in_dataset", r=ranker):
        status, body = r.rank({"features_source": source, "tracks": rows})
        return status, short(body)

    cases = []

    def add(case_id, segment, sent, expected, status, observed, confirmed, note, changed=False):
        cases.append({"id": case_id, "segment": segment,
                      "input": "изменённая строка" if changed else "строка набора", "sent": sent,
                      "expected_without_limitation": expected, "http_status": status, "observed": observed,
                      "confirmed": bool(confirmed), "note": note})

    # L1. Речь проходит фильтр «не музыка»
    st, body = rank(tracks["trolls"] + tracks["skit"])
    add("L1", "речь в музыкальном жанре (garage, funk)",
        "«Trolls - Teil 1» (аудиоспектакль, speechiness 0,91) и «That's How It Is - Skit» (0,891) с их жанрами",
        "обе записи отклонены как «не музыка»", st, body,
        st == 200 and len(body["results"]) == 2 and not body["rejected"],
        "правило 1.2 считает речь «не музыкой» только в жанрах comedy, children, kids, sleep, study; "
        "в garage и funk речь проходит и получает оценку модели")

    # L2. Настоящая музыка отклонена из-за слов в названии
    rain = tracks["rain"][0]
    st_a, body_a = rank([dict(rain, track_genre="ambient")])
    st_p, body_p = rank([dict(rain, track_genre="piano")])
    add("L2", "музыка с «шумовыми» словами в названии в фоновом жанре",
        "фортепианная пьеса «The Sound of Rain» (BigRicePiano), жанр заменён на ambient; для сравнения та же "
        "строка с жанром piano (в наборе у неё anime)",
        "в обоих случаях трек оценён", st_a, {"ambient": body_a, "piano": body_p},
        body_a.get("outcome") == "no_matches" and body_p.get("results"),
        "в фоновых жанрах (sleep, study, ambient, new-age, chill, children, kids) слова «sound of rain» "
        "считаются признаком записи природы; жанр ambient для этой пьесы выбрал я, в наборе у неё anime",
        changed=True)

    # L3. Неверный порядок двух своих треков почти при равных оценках
    st, body = rank(tracks["linkin"])
    first, second = sorted(body["results"], key=lambda c: c["rank_in_genre"])
    add("L3", "порядок своих треков одного жанра (alternative)",
        "IN MY REMAINS (popularity 63) и The Catalyst (36), Linkin Park",
        "первым стоит IN MY REMAINS", st,
        dict(body, popularity={"IN MY REMAINS": pop[("linkin", "LIVING THINGS")],
                               "The Catalyst": pop[("linkin", "A Thousand Suns")]},
             score_gap=round(abs(first["score"] - second["score"]), 4)),
        first["track_name"] == "The Catalyst",
        "оценки отличаются в четвёртом знаке, порядок по сути случайный; это пример M1 из задания 8, "
        "в жанре alternative ROC-AUC C3 внутри жанра 0,29")

    # L4. Lofi-переработка считается песней и получает метку хита
    st, body = rank(tracks["gulabi"])
    c = body["results"][0]
    add("L4", "версии без пометки, которую знает правило (Lofi)",
        "«Gulabi - Lofi» (popularity 36)",
        "тип «версия»", st,
        dict(body, popularity=pop[("gulabi", "Gulabi - Lofi")]),
        c["record_type"] == "песня" and c["potential_hit"] is True,
        "два отдельных факта. Слова Lofi нет в списке пометок версий правила 1.2 (в задании 6 Lofi оставлен, "
        "потому что это бывает и жанром). И отдельно модель даёт треку 0,964 и метку хита при popularity 36; "
        "метка от типа записи не зависит, у версии она была бы такой же")

    # L5. Одна и та же запись с разной популярностью
    st, body = rank(tracks["lund"])
    scores = {c["score"] for c in body["results"]}
    add("L5", "копии одной записи (альбом и сборник)",
        "Lund — Broken: альбом «Broken» (popularity 72) и сборник «Halloween & Alternative» (0)",
        "модель не может их различить; система хотя бы показывает, что это одна песня", st,
        dict(body, popularity={"Broken": pop[("lund", "Broken")],
                               "Halloween & Alternative": pop[("lund", "Halloween & Alternative")]}),
        len(scores) == 1 and all(c["potential_hit"] for c in body["results"])
        and sorted(c["rank_in_genre"] for c in body["results"]) == [1, 2],
        "аудиопризнаки одинаковые, оценка одинаковая 0,854, у обеих метка хита; при этом копии получают "
        "места 1 и 2, как две разные песни. Это D1 из задания 8: популярность зависит от релиза, а не только "
        "от звука")

    # L6. Жанр, которого нет ни в модели, ни в словаре
    base = tracks["lund"][0]
    st, body = rank([dict(base, track_genre="phonk")])
    add("L6", "новый жанр (нет среди 113 жанров и в словаре)",
        "Lund — Broken, жанр заменён на «phonk»",
        "трек оценён с учётом жанра", st, body,
        body["results"][0]["genre_source"] == "none" and body["results"][0]["potential_hit"] is None
        and "unknown_genre" in body["warnings"],
        "жанровой части оценки нет, метки хита нет, есть предупреждение unknown_genre. Оценка 0,309 "
        "вместо 0,854 с жанром chill", changed=True)

    # L7. Жанр по-русски в словаре 1.0
    st, body = rank([dict(base, track_genre="хип-хоп")])
    add("L7", "жанр, написанный по-русски",
        "Lund — Broken, жанр заменён на «хип-хоп»",
        "жанр узнан как hip-hop", st, body,
        body["results"][0]["genre_source"] == "none",
        "в словаре 1.0 русских названий нет; «хип-хоп» добавлен только в словарь 1.1 после решения "
        "дата-инженера (задание 12), а alpha работает на 1.0", changed=True)

    # L8. Признаки из другой программы: предупреждение есть, а оценка та же
    st_d, body_d = rank([base])
    st_o, body_o = rank([base], source="other_tool")
    add("L8", "признаки не из Spotify",
        "та же строка с features_source = other_tool",
        "система проверяет шкалы или не ставит оценку", st_o, {"in_dataset": body_d, "other_tool": body_o},
        "features_scale_unknown" in body_o["warnings"]
        and body_o["results"][0]["score"] == body_d["results"][0]["score"],
        "система только предупреждает (features_scale_unknown); проверить шкалу она не может, "
        "оценка считается как обычно", changed=True)

    # L9. Значение в другой шкале, но внутри диапазона train
    wrong = dict(base, danceability=round(base["danceability"] / 2, 4), loudness=-14.0)
    st, body = rank([wrong], source="other_tool")
    add("L9", "признаки в другой шкале, но внутри диапазонов train",
        f"Lund — Broken, danceability {base['danceability']} -> {wrong['danceability']}, loudness "
        f"{base['loudness']} -> -14.0 (как если бы их посчитала другая программа)",
        "отказ или пометка именно у этих значений", st,
        dict(body, score_spotify=round(body_d["results"][0]["score"], 4)),
        st == 200 and body["results"] and not body["rejected"] and body["warnings"] == ["features_scale_unknown"],
        "есть только общее предупреждение из-за other_tool; сами значения не проверяются, оценка 0,810 вместо "
        "0,854, метка хита осталась. Проверка диапазонов ловит только значения вне train (L10)", changed=True)

    # L9b. То же, но музыкант написал, что признаки из набора
    st, body = rank([wrong])
    add("L9b", "признаки в другой шкале, а в features_source написано in_dataset",
        "те же изменённые значения, что в L9, но features_source = in_dataset",
        "отказ или пометка", st, body,
        st == 200 and body["results"] and not body["rejected"] and not body["warnings"],
        "ни отказа, ни предупреждения: защита от чужой шкалы держится на том, честно ли музыкант ответил, "
        "откуда признаки", changed=True)

    # L10. Значение вне шкалы — отказ
    st, body = rank([dict(base, energy=75)])
    add("L10", "признак в процентах вместо доли",
        "Lund — Broken с energy = 75",
        "отказ по строке", st, body,
        body.get("outcome") == "invalid_input" and body["rejected"][0]["errors"] == ["out_of_range"],
        "граница L9: грубую ошибку шкалы система видит, правдоподобную — нет", changed=True)

    # L11. Модель недоступна
    st, body = rank(tracks["linkin"], r=failed)
    add("L11", "модель C3 недоступна (флаг --simulate-failure)",
        "те же два трека Linkin Park",
        "порядок своих треков", st, body,
        body["outcome"] == "fallback" and all(c["rank_in_genre"] is None for c in body["results"]),
        "резерв C1 даёт долю хитов жанра, одинаковую для обоих треков; порядка нет, выбрать трек можно")
    return cases


def genre_segments():
    """Что задание 8 измерило по жанрам на validation (C3, без пересчёта)."""
    with open(os.path.join(TASK8, "genres_within.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["ROC-AUC C3 внутри жанра"]]
    auc = sorted(((float(r["ROC-AUC C3 внутри жанра"]), r["жанр"], int(r["треков"])) for r in rows))
    with open(os.path.join(TASK8, "segments.csv"), encoding="utf-8") as f:
        seg = {r["сегмент"]: r for r in csv.DictReader(f)}
    rare = seg["жанры с редкими хитами (< 10 % в train)"]
    expl = seg["explicit"]
    return {
        "source": "zadanie-8-metrics/results/genres_within.csv, segments.csv (validation, C3)",
        "genres_with_auc": len(auc),
        "genres_auc_below_0_5": sum(a < 0.5 for a, _, _ in auc),
        "note": "точечные оценки без интервалов; ROC-AUC внутри жанра — разделение хитов и не хитов по всем "
                "исполнителям жанра, а не порядок треков одного исполнителя (это ПТИ)",
        "lowest": [{"genre": g, "tracks": n, "roc_auc_within_genre": a} for a, g, n in auc[:3]],
        "below_0_5": [{"genre": g, "tracks": n, "roc_auc_within_genre": a} for a, g, n in auc if a < 0.5],
        "rare_hit_genres": {"tracks": int(rare["треков"]), "hits": int(rare["хитов"]),
                            "recall": float(rare["recall"])},
        "explicit_pti": {"value": float(expl["ПТИ C3"]), "low": float(expl["ПТИ C3 нижняя"]),
                         "high": float(expl["ПТИ C3 верхняя"]), "artists_with_pairs": int(expl["исполнителей с парами"])},
    }


def system_version():
    cfg = alpha_config()

    def sha(key):
        with open(resolve(cfg[key]), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    return {"alpha": "zadanie-13-alpha", "module": "zadanie-12-knowledge-hitl/ranker", "model_version":
            cfg["expected_model_version"], "mode": cfg["mode"], "lexicon_file": cfg["lexicon_file"],
            "model_sha256": sha("model_file"), "fallback_sha256": sha("fallback_file"),
            "lexicon_sha256": sha("lexicon_file")}


def build():
    runtime = tempfile.mkdtemp()
    try:
        cases = run_cases(runtime)
    finally:
        shutil.rmtree(runtime, ignore_errors=True)
    return {"system": system_version(), "cases": cases, "genre_segments": genre_segments()}


def main(out=OUT):
    report = build()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    for c in report["cases"]:
        print(f"{c['id']:<4} {'да ' if c['confirmed'] else 'НЕТ'}  {c['segment']}")
    g = report["genre_segments"]
    print(f"жанры (задание 8): ROC-AUC внутри жанра ниже 0,5 в {g['genres_auc_below_0_5']} из "
          f"{g['genres_with_auc']}; хуже всего " + ", ".join(f"{x['genre']} {x['roc_auc_within_genre']}"
                                                         for x in g["lowest"]))
    print(f"записано: {os.path.relpath(out, HERE)}")
    return 0 if all(c["confirmed"] for c in report["cases"]) else 1


if __name__ == "__main__":
    sys.exit(main())
