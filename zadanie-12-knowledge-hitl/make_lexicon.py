"""Словарь жанров 1.0: как музыкант может написать жанр -> какой из 113 жанров модели это значит.

Запуск из папки задания:  python make_lexicon.py  ->  knowledge/genre_lexicon_1.0.json
Только стандартная библиотека. Список жанров берётся из model/model.json (это жанры train набора 1.1,
те же, что в Spotify Tracks Dataset, кроме songwriter — см. ниже).

Синонимы двух видов:
1. Варианты написания, которые строятся по правилам из самого названия жанра:
   «hip-hop» -> «hip hop», «hiphop»; «r-n-b» -> «r&b», «r and b», «rnb», «r'n'b»;
   «drum-and-bass» -> «drum & bass», «drum and bass», «drum n bass».
   Здесь смысл жанра не меняется, меняется только запись.
2. Ручные синонимы, у каждого записано основание. Их мало специально: если сомневаюсь, синоним не добавляю,
   тогда модуль скажет «жанр не знаком» и предложит выбрать, вместо того чтобы подставить не тот жанр.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "1.0"

MANUAL = {
    "songwriter": ("singer-songwriter",
                   "в исходном файле набора все 1000 треков жанра songwriter — это те же 1000 треков, что в "
                   "singer-songwriter (проверено по track_id); в наборе 1.1 повторы объединены, и жанр songwriter "
                   "исчез (задание 6)"),
    "dnb": ("drum-and-bass", "общепринятое сокращение drum and bass"),
    "d&b": ("drum-and-bass", "общепринятое сокращение drum and bass"),
    "d'n'b": ("drum-and-bass", "общепринятое сокращение drum and bass"),
}


def spelling_variants(genre):
    """Варианты записи одного и того же жанра."""
    out = {genre, genre.replace("-", " "), genre.replace("-", "")}
    for joiner in ("-n-", "-and-"):
        if joiner in genre:
            a, b = genre.split(joiner, 1)
            for j in (" & ", "&", " and ", " n ", "'n'", " 'n' ", "n"):
                out.add(f"{a}{j}{b}")
    return {v.strip() for v in out if v.strip()}


def normalize(text):
    """Как модуль приводит введённый жанр перед поиском: регистр, пробелы по краям и внутри."""
    return " ".join(str(text).lower().split())


def build(canonical):
    aliases, origin = {}, {}
    for g in canonical:
        for v in spelling_variants(g):
            v = normalize(v)
            if v in aliases and aliases[v] != g:
                raise ValueError(f"вариант «{v}» подходит к двум жанрам: {aliases[v]} и {g}")
            aliases[v], origin[v] = g, "написание"
    for alias, (g, reason) in MANUAL.items():
        alias = normalize(alias)
        if g not in canonical:
            raise ValueError(f"ручной синоним «{alias}» ведёт в жанр {g}, которого нет у модели")
        if alias in aliases and aliases[alias] != g:
            raise ValueError(f"ручной синоним «{alias}» конфликтует с {aliases[alias]}")
        aliases[alias], origin[alias] = g, "вручную"
    return {
        "version": VERSION,
        "description": "словарь жанров: введённое музыкантом название -> жанр модели C3",
        "canonical_source": "113 жанров train набора 1.1 (model/model.json), таксономия жанров Spotify Tracks Dataset",
        "normalization": "нижний регистр, пробелы по краям убираются, несколько пробелов подряд -> один",
        "canonical": sorted(canonical),
        "aliases": dict(sorted(aliases.items())),
        "manual": {normalize(a): {"genre": g, "reason": r} for a, (g, r) in MANUAL.items()},
        "changes": [],
    }


def main():
    with open(os.path.join(HERE, "model", "model.json"), encoding="utf-8") as f:
        canonical = list(json.load(f)["weights"]["genres"])
    lex = build(canonical)
    os.makedirs(os.path.join(HERE, "knowledge"), exist_ok=True)
    path = os.path.join(HERE, "knowledge", f"genre_lexicon_{VERSION}.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(lex, f, ensure_ascii=False, indent=1)
        f.write("\n")
    extra = len(lex["aliases"]) - len(canonical)
    print(f"жанров: {len(canonical)}, записей в словаре: {len(lex['aliases'])} (из них синонимов {extra}, "
          f"ручных {len(MANUAL)})")


if __name__ == "__main__":
    main()
