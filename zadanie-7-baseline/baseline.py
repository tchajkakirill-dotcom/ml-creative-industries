"""Baseline для прогноза популярности треков: набор 1.1 из задания 6, оценка только на validation.

Запуск из папки задания:  python baseline.py
Результаты (папка results/): metrics.csv, intervals.csv, validation_predictions.csv, cases.csv, slices.csv,
errors_breakdown.csv, genres.csv, settings.json, environment.json, files_sha256.txt.

Модуль разделён на шаги: данные -> модели -> порог -> метрики -> интервалы -> разбор ошибок и случаи.
Файл набора читается целиком, но строки test отбрасываются сразу после чтения и в модели не попадают.
"""
import hashlib
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (f1_score, mean_absolute_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
PREP_DIR = os.path.join(HERE, "..", "zadanie-6-annotation")
DATA = os.path.join(PREP_DIR, "data", "spotify_tracks_v1.1.csv")
MANIFEST = os.path.join(PREP_DIR, "results", "dataset_version.json")
RESULTS = os.path.join(HERE, "results")

C0, C1, C2, C3 = ("C0 частотный класс (всегда «не хит»)", "C1 доля хитов в жанре",
                  "C2 логистическая регрессия: аудио", "C3 логистическая регрессия: аудио + жанр")
R0, R0M, R1, R2, R3 = ("R0 средняя популярность train", "R0м медиана популярности train",
                       "R1 средняя популярность жанра", "R2 гребневая регрессия: аудио",
                       "R3 гребневая регрессия: аудио + жанр")

# ---------------- Настройки (фиксируются до запуска) ----------------
SETTINGS = {
    "data_version": "1.1",
    "train_split": "train",
    "eval_split": "validation",
    "target_classification": "hit = popularity >= 50",
    "target_regression": "popularity (0–100)",
    "audio_features": ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
                       "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "time_signature",
                       "explicit"],
    "genre_feature": "track_genre",
    "logistic_regression": {"C": 1.0, "solver": "lbfgs", "max_iter": 2000},
    "ridge": {"alpha": 1.0},
    "regression_clip": [0, 100],
    "scaling": "StandardScaler внутри пайплайна, обучается только на train",
    "threshold_rule": "порог по train: доля предсказанных хитов на train = доле хитов на train",
    "genre_rule": "жанр включается в основной baseline, если ROC-AUC логистической регрессии с жанром "
                  "выше, чем без жанра, не меньше чем на 0.02 на validation",
    "genre_rule_min_gain": 0.02,
    "random_seed": "модели детерминированы (lbfgs, Ridge, частоты); seed 42 нужен только бутстрепу",
    "bootstrap": {"resamples": 500, "seed": 42, "unit": "основной исполнитель (группа целиком)"},
    "cases_per_group": 5,
    "threshold_zone": [45, 54],
}


def params_hash(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- 1. Данные ----------------
def load_data(path=DATA, manifest_path=MANIFEST):
    """Читает набор 1.1, сверяет контрольную сумму и возвращает только train и validation."""
    if not os.path.exists(path):
        sys.path.insert(0, PREP_DIR)
        import prepare_data  # создаёт набор 1.1 и при необходимости скачивает исходный файл
        prepare_data.main()
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if sha256_file(path) != manifest["output_sha256"]:
        raise RuntimeError("файл набора не совпадает с версией 1.1 из dataset_version.json")
    df = pd.read_csv(path)
    df = df[df["split"].isin(["train", "validation"])].reset_index(drop=True)  # test отбрасывается здесь
    return df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "validation"].reset_index(drop=True)


# ---------------- 2. Модели ----------------
def audio_pipeline(model):
    return make_pipeline(StandardScaler(), model)


def audio_genre_pipeline(model, audio):
    pre = ColumnTransformer([("num", StandardScaler(), audio),
                             ("genre", OneHotEncoder(handle_unknown="ignore"), [SETTINGS["genre_feature"]])])
    return make_pipeline(pre, model)


def genre_rate(train, column, valid):
    """Частотная модель: среднее column в жанре по train; неизвестный жанр получает общее среднее train.
    Возвращает (оценки validation, оценки train)."""
    rates = train.groupby(SETTINGS["genre_feature"])[column].mean()
    fallback = train[column].mean()
    return (valid[SETTINGS["genre_feature"]].map(rates).fillna(fallback).to_numpy(),
            train[SETTINGS["genre_feature"]].map(rates).to_numpy())


def classification_scores(train, valid):
    """Оценка «вероятности хита» каждой моделью: словарь имя -> (оценки train, оценки validation)."""
    audio = SETTINGS["audio_features"]
    y = train["hit"]
    out = {C0: (np.zeros(len(train)), np.zeros(len(valid)))}
    v, t = genre_rate(train, "hit", valid)
    out[C1] = (t, v)
    lr = audio_pipeline(LogisticRegression(**SETTINGS["logistic_regression"])).fit(train[audio], y)
    out[C2] = (lr.predict_proba(train[audio])[:, 1], lr.predict_proba(valid[audio])[:, 1])
    cols = audio + [SETTINGS["genre_feature"]]
    lrg = audio_genre_pipeline(LogisticRegression(**SETTINGS["logistic_regression"]), audio).fit(train[cols], y)
    out[C3] = (lrg.predict_proba(train[cols])[:, 1], lrg.predict_proba(valid[cols])[:, 1])
    return out


def regression_predictions(train, valid):
    audio = SETTINGS["audio_features"]
    y = train["popularity"]
    lo, hi = SETTINGS["regression_clip"]
    cols = audio + [SETTINGS["genre_feature"]]
    return {
        R0: np.full(len(valid), y.mean()),
        R0M: np.full(len(valid), y.median()),
        R1: genre_rate(train, "popularity", valid)[0],
        R2: np.clip(audio_pipeline(Ridge(**SETTINGS["ridge"])).fit(train[audio], y).predict(valid[audio]), lo, hi),
        R3: np.clip(audio_genre_pipeline(Ridge(**SETTINGS["ridge"]), audio).fit(train[cols], y).predict(valid[cols]),
                    lo, hi),
    }


# ---------------- 3. Порог ----------------
def train_threshold(train_scores, prevalence):
    """Порог, при котором на train доля предсказанных хитов равна доле настоящих хитов.
    Считается по оценкам на самом train (для C1 и C3 это оценки на обучающих данных); validation не используется."""
    if np.all(train_scores == train_scores[0]):
        return np.inf  # константная модель: хитов не предсказывает
    return float(np.quantile(train_scores, 1 - prevalence))


# ---------------- 4. Метрики ----------------
def classification_metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y, score),
        "F1": f1_score(y, pred, zero_division=0),
        # precision не определена, если модель не предсказала ни одного хита (C0) — тогда пусто
        "precision": precision_score(y, pred, zero_division=0) if pred.sum() else np.nan,
        "recall": recall_score(y, pred, zero_division=0),
        "доля предсказанных хитов": pred.mean(),
    }


def regression_metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "R2": r2_score(y, pred)}


# ---------------- 5. Интервалы ----------------
def bootstrap_diff(valid, metric, pred_a, pred_b, target, settings=SETTINGS):
    """95-% интервал разницы метрики (a − b) на validation. Бутстреп по основным исполнителям, а не по трекам:
    треки одного исполнителя зависимы. Возвращает (нижняя, верхняя граница, число пропущенных повторов)."""
    rng = np.random.default_rng(settings["bootstrap"]["seed"])
    uniq, inv = np.unique(valid["primary_artist"].to_numpy(), return_inverse=True)
    idx_by_group = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    y = valid[target].to_numpy()
    diffs, skipped = [], 0
    for _ in range(settings["bootstrap"]["resamples"]):
        idx = np.concatenate([idx_by_group[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if metric is roc_auc_score and len(np.unique(y[idx])) < 2:
            skipped += 1
            continue
        diffs.append(metric(y[idx], pred_a[idx]) - metric(y[idx], pred_b[idx]))
    if not diffs:
        raise RuntimeError("бутстреп не дал ни одного повтора с обоими классами")
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi), skipped


# ---------------- 6. Разбор ошибок и случаи ----------------
def error_breakdown(valid, pred, zone):
    """Статистика по всем ответам основного baseline на validation (не выборочно)."""
    df = valid.assign(pred=pred)
    tp = (df.hit == 1) & (df.pred == 1)
    fp = (df.hit == 0) & (df.pred == 1)
    fn = (df.hit == 1) & (df.pred == 0)
    tn = (df.hit == 0) & (df.pred == 0)
    in_zone = df.popularity.between(*zone)
    errors = fp | fn
    by_genre = df.groupby("track_genre").agg(треков=("hit", "size"), доля_хитов=("hit", "mean"),
                                              доля_предсказанных_хитов=("pred", "mean"))
    uniform = int(((by_genre["доля_предсказанных_хитов"] == 0) | (by_genre["доля_предсказанных_хитов"] == 1)).sum())
    rows = [
        ("верные хиты (TP)", int(tp.sum())), ("верные «не хит» (TN)", int(tn.sum())),
        ("ложные хиты (FP)", int(fp.sum())), ("пропущенные хиты (FN)", int(fn.sum())),
        ("всего ошибок", int(errors.sum())),
        (f"ошибок с popularity {zone[0]}–{zone[1]}", int((errors & in_zone).sum())),
        (f"доля ошибок с popularity {zone[0]}–{zone[1]}", round(float((errors & in_zone).sum() / errors.sum()), 4)),
        (f"доля треков validation с popularity {zone[0]}–{zone[1]}", round(float(in_zone.mean()), 4)),
        ("ложных хитов с popularity = 0", int((fp & (df.popularity == 0)).sum())),
        ("доля ложных хитов с popularity = 0", round(float((fp & (df.popularity == 0)).sum() / fp.sum()), 4)),
        ("жанров в validation", int(len(by_genre))),
        ("жанров, где всем трекам дан один и тот же ответ", uniform),
    ]
    return pd.DataFrame(rows, columns=["показатель", "значение"]), by_genre.round(4)


def pick_cases(valid, score, pred, threshold, n):
    """По n самых уверенных ответов в группах TP, TN, FP, FN и n ответов с оценкой ближе всего к порогу.
    Порядок стабильный: при равных оценках — по track_id."""
    df = valid.assign(score=score, pred=pred, duration_min=(valid["duration_ms"] / 60000).round(1),
                      distance=np.abs(score - threshold))
    groups = [
        ("верно: хит (TP)", (df.hit == 1) & (df.pred == 1), "score", False),
        ("верно: не хит (TN)", (df.hit == 0) & (df.pred == 0), "score", True),
        ("ошибка: ложный хит (FP)", (df.hit == 0) & (df.pred == 1), "score", False),
        ("ошибка: пропущенный хит (FN)", (df.hit == 1) & (df.pred == 0), "score", True),
        ("у порога: оценка ближе всего к порогу", np.ones(len(df), bool), "distance", True),
    ]
    parts = [df[mask].sort_values([key, "track_id"], ascending=[asc, True]).head(n).assign(group=name)
             for name, mask, key, asc in groups]
    cols = ["group", "track_id", "artists", "track_name", "track_genre", "record_type", "popularity", "hit", "pred",
            "score", "duration_min", "tempo", "danceability", "energy", "valence", "acousticness", "instrumentalness"]
    return pd.concat(parts)[cols]


def run(results_dir=RESULTS):
    os.makedirs(results_dir, exist_ok=True)
    out = lambda name: os.path.join(results_dir, name)  # noqa: E731
    train, valid = load_data()
    prevalence = train["hit"].mean()

    # метрики всех моделей
    rows, scores, thresholds = [], classification_scores(train, valid), {}
    for name, (s_train, s_valid) in scores.items():
        thresholds[name] = train_threshold(s_train, prevalence)
        rows.append({"задача": "классификация «хит»", "модель": name,
                     **classification_metrics(valid["hit"], s_valid, thresholds[name])})
    reg = regression_predictions(train, valid)
    for name, pred in reg.items():
        rows.append({"задача": "регрессия popularity", "модель": name, **regression_metrics(valid["popularity"], pred)})
    metrics = pd.DataFrame(rows)

    # правило про жанр (записано в SETTINGS до запуска)
    auc = metrics.set_index("модель")["ROC-AUC"]
    gain = auc[C3] - auc[C2]
    use_genre = bool(gain >= SETTINGS["genre_rule_min_gain"])
    main_c, main_r = (C3, R3) if use_genre else (C2, R2)
    metrics["основной baseline"] = metrics["модель"].isin([main_c, main_r])
    metrics.round(4).to_csv(out("metrics.csv"), index=False, lineterminator="\n")

    # интервалы разниц (бутстреп по исполнителям)
    sv = {k: v[1] for k, v in scores.items()}
    neg_mae = lambda y, p: -mean_absolute_error(y, p)  # noqa: E731  (больше — лучше, как у ROC-AUC)
    comparisons = [
        ("ROC-AUC", "C3 − C1: вклад аудио поверх жанра", roc_auc_score, sv[C3], sv[C1], "hit"),
        ("ROC-AUC", "C3 − C2: вклад жанра поверх аудио", roc_auc_score, sv[C3], sv[C2], "hit"),
        ("−MAE", "R3 − R1: вклад аудио поверх жанра", neg_mae, reg[R3], reg[R1], "popularity"),
    ]
    intervals = []
    for metric_name, name, fn, a, b, target in comparisons:
        lo, hi, skipped = bootstrap_diff(valid, fn, a, b, target)
        point = fn(valid[target], a) - fn(valid[target], b)
        intervals.append({"сравнение": name, "метрика": metric_name, "разница": point, "нижняя 2.5 %": lo,
                          "верхняя 97.5 %": hi, "пропущено повторов": skipped})
    intervals = pd.DataFrame(intervals)
    intervals.round(4).to_csv(out("intervals.csv"), index=False, lineterminator="\n")

    # все ответы основного baseline на validation
    s_main = np.round(scores[main_c][1], 4)
    pred_main = (scores[main_c][1] >= thresholds[main_c]).astype(int)
    valid[["track_id", "artists", "track_name", "track_genre", "record_type", "popularity", "hit"]].assign(
        score=s_main, pred=pred_main).to_csv(out("validation_predictions.csv"), index=False, lineterminator="\n")
    pick_cases(valid, s_main, pred_main, thresholds[main_c], SETTINGS["cases_per_group"]).to_csv(
        out("cases.csv"), index=False, lineterminator="\n")
    breakdown, genres = error_breakdown(valid, pred_main, SETTINGS["threshold_zone"])
    breakdown.to_csv(out("errors_breakdown.csv"), index=False, lineterminator="\n")
    genres.to_csv(out("genres.csv"), lineterminator="\n")

    # срезы; срезы по целевой переменной — только диагностика, не метрика качества
    seg = [
        ("все", np.ones(len(valid), bool), "качество"),
        ("песня", valid["record_type"] == "песня", "качество"),
        ("версия", valid["record_type"] == "версия", "качество"),
        ("explicit", valid["explicit"].astype(bool), "качество"),
        ("не explicit", ~valid["explicit"].astype(bool), "качество"),
        ("popularity = 0", valid["popularity"] == 0, "диагностика: срез по целевой переменной"),
        ("popularity > 0", valid["popularity"] > 0, "диагностика: срез по целевой переменной"),
    ]
    slices = []
    for name, mask, kind in seg:
        y, s, p = valid.loc[mask, "hit"], scores[main_c][1][mask], pred_main[mask]
        slices.append({"срез": name, "тип": kind, "треков": int(mask.sum()), "доля хитов": y.mean(),
                       "ROC-AUC": roc_auc_score(y, s) if y.nunique() == 2 else np.nan,
                       "F1": f1_score(y, p, zero_division=0) if y.sum() else np.nan,
                       "доля предсказанных хитов": p.mean()})
    pd.DataFrame(slices).round(4).to_csv(out("slices.csv"), index=False, lineterminator="\n")

    settings = dict(SETTINGS, params_hash=params_hash(SETTINGS), data_sha256=sha256_file(DATA),
                    train_rows=len(train), validation_rows=len(valid), train_hit_share=round(prevalence, 4),
                    thresholds={k: (None if np.isinf(v) else round(v, 4)) for k, v in thresholds.items()},
                    genre_auc_gain=round(float(gain), 4), genre_included=use_genre,
                    main_baseline=[main_c, main_r])
    with open(out("settings.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    with open(out("environment.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                   "pandas": pd.__version__, "numpy": np.__version__}, f, indent=2)

    # контрольные суммы результатов: по ним видно, что повторный запуск дал те же файлы
    names = sorted(f for f in os.listdir(results_dir) if f not in ("files_sha256.txt", "run_output.txt"))
    with open(out("files_sha256.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{sha256_file(out(n))}  {n}\n" for n in names)

    pd.set_option("display.width", 220)
    print(f"train: {len(train)}, validation: {len(valid)}, доля хитов в train: {prevalence:.3f}")
    print(metrics.round(3).to_string(index=False))
    print(f"\nПрирост ROC-AUC от жанра (C3 − C2): {gain:.3f} -> жанр {'включён' if use_genre else 'не включён'}; "
          f"основной baseline: {main_c}; {main_r}")
    print(intervals.round(4).to_string(index=False))
    print()
    print(breakdown.to_string(index=False))
    print("\nХеш настроек:", settings["params_hash"])
    return metrics


if __name__ == "__main__":
    run()
