"""Прогноз популярности из командной строки.

Пример (из корня репозитория):
    python zadanie-1-plan/predict.py --danceability 0.7 --energy 0.8
    python zadanie-1-plan/predict.py --danceability 0.7 --energy 0.8 --genre hip-hop
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import popularity

OPTIONAL = ["loudness", "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "tempo", "duration_ms"]


def main(argv=None):
    p = argparse.ArgumentParser(description="Прогноз популярности трека (0–100)")
    p.add_argument("--danceability", type=float, required=True, help="танцевальность, 0–1")
    p.add_argument("--energy", type=float, required=True, help="энергичность, 0–1")
    p.add_argument("--genre", default="pop", help="жанр из набора Spotify, по умолчанию pop")
    p.add_argument("--explicit", action="store_true", help="есть ненормативная лексика")
    for name in OPTIONAL:
        p.add_argument("--" + name.replace("_", "-"), dest=name, type=float, default=None)
    a = p.parse_args(argv)

    model, meta = popularity.load()
    values = {"danceability": a.danceability, "energy": a.energy,
              "track_genre": a.genre, "explicit": int(a.explicit)}
    values.update({n: getattr(a, n) for n in OPTIONAL})
    try:
        score = popularity.predict(model, meta, values)
    except ValueError as e:
        print("Ошибка ввода:", e)
        return 2
    print(f"danceability={a.danceability}, energy={a.energy}, жанр={a.genre}")
    print(f"Прогноз популярности: {score:.0f} из 100")
    return 0


if __name__ == "__main__":
    sys.exit(main())
