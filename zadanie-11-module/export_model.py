"""Выгрузка модели C3 из задания 7 в обычный JSON для модуля.

Запуск из папки задания:  python export_model.py
Нужны pandas и scikit-learn (requirements.txt в корне репозитория) и набор 1.1 из задания 6.
Самому модулю (папка ranker) эти пакеты не нужны: он читает только model/model.json и model/genre_rates.json.

Что делает:
1. обучает C3 ровно как в задании 7 (те же настройки, только train);
2. записывает в model/model.json среднее и разброс признаков, список жанров, коэффициенты, порог и
   диапазоны признаков; в model/genre_rates.json — долю хитов по жанрам для резервного пути (вариант C1);
3. проверяет, что оценка, посчитанная по формуле из JSON, совпадает с predict_proba из sklearn
   на всех треках validation и с файлом прогнозов задания 7. Если не совпадает, файлы не записываются.
"""
import hashlib
import json
import math
import os
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-6-annotation"))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-7-baseline"))

import baseline as b  # noqa: E402

MODEL_VERSION = "1.0"
MODEL_DIR = os.path.join(HERE, "model")
RESULTS_DIR = os.path.join(HERE, "results")
EXAMPLES_DIR = os.path.join(HERE, "examples")
RAW_DATA = os.path.join(HERE, "..", "zadanie-6-annotation", "data", "dataset.csv")
INPUT_COLUMNS = ["track_id", "artists", "track_name", "album_name", "track_genre"]  # track_id модуль не читает
TASK7_PREDICTIONS = os.path.join(HERE, "..", "zadanie-7-baseline", "results", "validation_predictions.csv")
INTEGER_FEATURES = ["key", "mode", "time_signature"]  # в наборе это целые числа
FALLBACK_HASHED = ["overall", "genres", "features", "feature_ranges"]


def canonical_sha256(obj):
    """Хеш содержимого, а не файла: не зависит от отступов и переводов строк."""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def formula_score(weights, row):
    """Та же формула, что в ranker/core.py: сигмоида от линейной комбинации стандартизованных признаков."""
    z = weights["intercept"]
    for f, mean, scale, coef in zip(weights["features"], weights["mean"], weights["scale"], weights["coef"]):
        z += coef * (float(row[f]) - mean) / scale
    g = weights["genres"].get(row["track_genre"])
    if g is not None:
        z += g
    return 1.0 / (1.0 + math.exp(-z))


def run(model_dir=MODEL_DIR, results_dir=RESULTS_DIR):
    train, valid = b.load_data()
    audio = b.SETTINGS["audio_features"]
    cols = audio + [b.SETTINGS["genre_feature"]]
    pipe = b.audio_genre_pipeline(LogisticRegression(**b.SETTINGS["logistic_regression"]), audio)
    pipe.fit(train[cols], train["hit"])
    pre, lr = pipe.steps[0][1], pipe.steps[-1][1]
    scaler = pre.named_transformers_["num"]
    encoder = pre.named_transformers_["genre"]
    coef = lr.coef_[0]
    n = len(audio)

    weights = {
        "features": audio,
        "mean": [float(x) for x in scaler.mean_],
        "scale": [float(x) for x in scaler.scale_],
        "coef": [float(x) for x in coef[:n]],
        "genres": {g: float(c) for g, c in zip(encoder.categories_[0], coef[n:])},
        "intercept": float(lr.intercept_[0]),
    }

    # порог — то же правило, что в задании 7 (по оценкам на train)
    train_scores = pipe.predict_proba(train[cols])[:, 1]
    threshold = b.train_threshold(train_scores, train["hit"].mean())

    # 1) формула из JSON против sklearn на всём validation
    sk = pipe.predict_proba(valid[cols])[:, 1]
    mine = np.array([formula_score(weights, r) for r in valid[cols].to_dict("records")])
    max_diff_sklearn = float(np.max(np.abs(sk - mine)))
    # 2) против прогнозов задания 7 (там оценки округлены до 4 знаков)
    task7 = pd.read_csv(TASK7_PREDICTIONS).set_index("track_id")["score"]
    mine_by_id = pd.Series(mine, index=valid["track_id"])
    max_diff_task7 = float(np.max(np.abs(mine_by_id.loc[task7.index].round(4) - task7)))
    if max_diff_sklearn > 1e-9 or max_diff_task7 > 0:
        raise RuntimeError(f"формула не совпала: со sklearn {max_diff_sklearn}, с заданием 7 {max_diff_task7}")

    ranges = {}
    for f in audio:
        if f == "explicit":
            continue
        ranges[f] = {"min": float(train[f].min()), "max": float(train[f].max()),
                     "integer": f in INTEGER_FEATURES}

    data_sha = b.sha256_file(b.DATA)
    model = {
        "name": "C3",
        "description": "логистическая регрессия: 14 аудиопризнаков + жанр (задание 7)",
        "model_version": MODEL_VERSION,
        "data_version": "1.1",
        "data_sha256": data_sha,
        "trained_on": "train набора 1.1, test не используется",
        "baseline_settings_hash": b.params_hash(b.SETTINGS),
        "threshold": threshold,  # без округления, как в задании 7 (там 0,3915 — это округлённая запись)
        "threshold_rule": b.SETTINGS["threshold_rule"],
        "feature_ranges": ranges,
        "exported_with": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
        "weights_sha256": canonical_sha256(weights),
        "weights": weights,
    }

    rates = train.groupby("track_genre")["hit"].mean()
    fallback = {
        "name": "C1",
        "description": "доля хитов в жанре по train (задание 7), резервный путь",
        "data_version": "1.1",
        "data_sha256": data_sha,
        "overall": float(train["hit"].mean()),
        "genres": {g: float(v) for g, v in rates.items()},
        # копия списка признаков и диапазонов: проверка ввода должна работать и при испорченном model.json
        "features": audio,
        "feature_ranges": ranges,
    }
    fallback["sha256"] = canonical_sha256({k: fallback[k] for k in FALLBACK_HASHED})

    os.makedirs(model_dir, exist_ok=True)
    for name, obj in (("model.json", model), ("genre_rates.json", fallback)):
        with open(os.path.join(model_dir, name), "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.write("\n")

    check = {
        "validation_tracks": int(len(valid)),
        "max_abs_diff_vs_sklearn": max_diff_sklearn,
        "max_abs_diff_vs_task7_rounded_4": max_diff_task7,
        "threshold_exact": threshold,
        "genres": len(weights["genres"]),
        "train_tracks": int(len(train)),
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "export_check.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(check, f, ensure_ascii=False, indent=1)
        f.write("\n")
    for k, v in check.items():
        print(f"{k}: {v}")
    print("weights_sha256:", model["weights_sha256"])
    return valid


def write_examples(valid, examples_dir=EXAMPLES_DIR):
    """Входы для примеров и сложных случаев — настоящие строки набора, только validation (test не трогаю).

    tracks_example.csv      — все 7 треков Eazy-E из validation (обычный случай: два жанра, оригинал и ремикс);
    tracks_example_excel.csv — те же строки так, как их сохранит русский Excel: «;» и десятичная запятая;
    extra_rows.json         — два трека Кипелова (кириллица) и одна запись White Noise for Babies из исходного
                              файла (её правило 1.2 убрало из набора как «не музыку»).
    """
    cols = INPUT_COLUMNS + b.SETTINGS["audio_features"]
    os.makedirs(examples_dir, exist_ok=True)
    eazy = valid[valid["primary_artist"] == "Eazy-E"].sort_values("track_id")[cols]
    eazy.to_csv(os.path.join(examples_dir, "tracks_example.csv"), index=False, lineterminator="\n")
    eazy.to_csv(os.path.join(examples_dir, "tracks_example_excel.csv"), index=False, sep=";", decimal=",",
                lineterminator="\n")
    kip = valid[valid["primary_artist"] == "Кипелов"].sort_values("track_id")[cols]
    raw = pd.read_csv(RAW_DATA)
    noise = raw[(raw["artists"] == "White Noise for Babies") & (raw["track_name"] == "Soft White Noise")]
    extra = {"kipelov": kip.to_dict("records"), "white_noise": noise[cols].head(1).to_dict("records")}
    with open(os.path.join(examples_dir, "extra_rows.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(extra, f, ensure_ascii=False, indent=1, default=lambda x: x.item())
        f.write("\n")
    print("примеры:", len(eazy), "+", len(kip), "+", len(extra["white_noise"]))


if __name__ == "__main__":
    write_examples(run())
