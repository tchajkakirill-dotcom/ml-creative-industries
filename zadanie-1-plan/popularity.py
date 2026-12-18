"""Загрузка модели и прогноз популярности. Общий код для app.py и predict.py."""
import json
import math
import os

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "model.joblib")
META_PATH = os.path.join(HERE, "model", "metrics.json")

REQUIRED = ["danceability", "energy"]
UNIT = ("danceability", "energy", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence")  # доли от 0 до 1


def load():
    """Возвращает (модель, метаданные). Если файла модели нет или он не открывается,
    модель обучается заново (нужен интернет, чтобы скачать набор)."""
    try:
        model = joblib.load(MODEL_PATH)
        with open(META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        print("Модель не загрузилась (", type(e).__name__, "), обучаю заново...")
        import train_model
        train_model.main()
        model = joblib.load(MODEL_PATH)
        with open(META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
    return model, meta


def check_input(values, meta):
    """Проверка ввода. Возвращает список ошибок (пустой, если всё в порядке)."""
    errors = []
    for name in REQUIRED:
        if values.get(name) is None:
            errors.append(f"не задан обязательный признак {name}")
    for name, v in values.items():
        if name == "track_genre" or v is None:
            continue
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            errors.append(f"{name} должен быть числом, получено {v!r}")
            continue
        if name in UNIT and not 0 <= v <= 1:
            errors.append(f"{name} должен быть от 0 до 1, получено {v}")
        if name in ("tempo", "duration_ms") and v <= 0:
            errors.append(f"{name} должен быть больше 0")
        if name == "loudness" and not -60 <= v <= 5:
            errors.append(f"loudness должен быть от -60 до 5 дБ, получено {v}")
        if name == "explicit" and v not in (0, 1):
            errors.append("explicit должен быть 0 или 1")
    genre = values.get("track_genre")
    if genre is not None and genre not in meta["genres"]:
        errors.append(f"неизвестный жанр {genre!r}")
    return errors


def predict(model, meta, values):
    """values — словарь признаков; не заданные берутся по медиане обучающей выборки.
    Возвращает прогноз популярности 0–100 (float)."""
    errors = check_input(values, meta)
    if errors:
        raise ValueError("; ".join(errors))
    row = dict(meta["defaults"])
    row["track_genre"] = values.get("track_genre") or "pop"
    row.update({k: v for k, v in values.items() if v is not None})
    x = pd.DataFrame([row])[meta["features"]]
    return float(min(100, max(0, model.predict(x)[0])))
