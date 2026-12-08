"""Задание 9: эксперимент E01 — проверка гипотезы H1 из задания 8.

H1: если разрешить коэффициентам при аудиопризнаках различаться по жанрам (произведения 10 стандартизованных
непрерывных аудиопризнаков на one-hot жанра), ПТИ на парах одного жанра на validation вырастет минимум на 0,03.

Запуск из папки задания:  python experiment.py
Baseline — модель C3 из задания 7 (тот же пайплайн, тот же код). Кандидат — тот же пайплайн плюс один блок
признаков «аудио × жанр». Всё остальное (набор 1.1, split, параметры модели, правило порога, метрики задания 8,
бутстреп) не меняется. Test не используется: строки test отбрасываются в baseline.load_data.
Результаты — в results/ (контрольные суммы — results/files_sha256.txt).
"""
import hashlib
import json
import os
import platform
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in ("zadanie-6-annotation", "zadanie-7-baseline", "zadanie-8-metrics"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))

import analysis as a8  # noqa: E402  (задание 8: сегменты, записи «не музыка»)
import baseline as b  # noqa: E402  (задание 7: данные, модель C3, правило порога)
import metrics as m  # noqa: E402  (задание 8: ПТИ и бутстреп по исполнителям)

RESULTS = os.path.join(HERE, "results")
BASE, CAND = "C3 (baseline)", "C3 + аудио × жанр (кандидат)"

# ---------------- Настройки E01 (зафиксированы в experiment_plan.md до запуска) ----------------
SETTINGS = {
    "experiment": "E01",
    "hypothesis": "H1 из zadanie-8-metrics/hypothesis.md",
    "baseline": "C3: LogisticRegression на 14 аудиопризнаках (StandardScaler) + one-hot жанра",
    "candidate": "C3 + произведения 10 стандартизованных непрерывных аудиопризнаков на one-hot жанра",
    "changed_factor": "признаки: блок взаимодействий «аудио × жанр»",
    "interaction_features": ["danceability", "energy", "loudness", "speechiness", "acousticness",
                             "instrumentalness", "liveness", "valence", "tempo", "duration_ms"],
    "not_interacted": ["key", "mode", "time_signature", "explicit"],
    "data_version": "1.1",
    "selection_split": "validation",
    "final_split": "test — в E01 не открывается",
    "logistic_regression": b.SETTINGS["logistic_regression"],
    "threshold_rule": b.SETTINGS["threshold_rule"],
    "main_metric": "ПТИ на парах одного жанра (metric_spec.md задания 8)",
    "min_gap": m.MIN_GAP,
    "min_gain": 0.03,
    "guards": {"ПТИ на всех парах": 0.541, "ROC-AUC": 0.782, "precision": 0.518},
    "bootstrap": {"resamples": 500, "seed": 42, "unit": "основной исполнитель"},
    "decision_rule": "не сошлась за max_iter -> проверить дополнительно; H1 подтверждена -> включить; "
                     "иначе -> не включать",
    "small_genre_train_tracks": 300,
    "examples_per_group": 3,
}


# ---------------- 1. Модели ----------------
class GenreInteractions(BaseEstimator, TransformerMixin):
    """Произведения стандартизованных признаков на one-hot жанра: столбец «признак × жанр» равен
    стандартизованному значению признака у треков этого жанра и 0 у остальных. Неизвестный жанр — все нули.
    Масштаб и список жанров берутся только из данных, на которых вызван fit (train)."""

    def __init__(self, features, genre):
        self.features = features
        self.genre = genre

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X[self.features])
        self.genres_ = np.array(sorted(X[self.genre].unique()), dtype=object)  # отсортированы для searchsorted
        return self

    def transform(self, X):
        z = self.scaler_.transform(X[self.features])
        n, k = z.shape
        n_genres = len(self.genres_)
        g = X[self.genre].to_numpy(dtype=object)
        pos = np.searchsorted(self.genres_, g)
        known = (pos < n_genres) & (self.genres_[np.minimum(pos, n_genres - 1)] == g)
        rows = np.repeat(np.flatnonzero(known), k)
        cols = np.tile(np.arange(k), int(known.sum())) * n_genres + np.repeat(pos[known], k)
        return sparse.csr_matrix((z[known].ravel(), (rows, cols)), shape=(n, k * n_genres))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{f} × {g}" for f in self.features for g in self.genres_], dtype=object)


def model_columns():
    return b.SETTINGS["audio_features"] + [b.SETTINGS["genre_feature"]]


def baseline_pipeline():
    """Ровно C3 из задания 7: тот же код построения пайплайна."""
    return b.audio_genre_pipeline(LogisticRegression(**b.SETTINGS["logistic_regression"]), b.SETTINGS["audio_features"])


def candidate_pipeline():
    """C3 и один добавленный блок признаков. Первые два блока совпадают с C3 столбец в столбец."""
    audio, genre, inter = b.SETTINGS["audio_features"], b.SETTINGS["genre_feature"], SETTINGS["interaction_features"]
    pre = ColumnTransformer([("num", StandardScaler(), audio),
                             ("genre", OneHotEncoder(handle_unknown="ignore"), [genre]),
                             ("audio_x_genre", GenreInteractions(inter, genre), inter + [genre])])
    return make_pipeline(pre, LogisticRegression(**b.SETTINGS["logistic_regression"]))


def fit(pipe, train):
    """Обучение с записью предупреждения о несходимости (по плану оно не исправляется, а записывается)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(train[model_columns()], train["hit"])
    n_iter = int(pipe[-1].n_iter_[0])
    converged = (not any(issubclass(w.category, ConvergenceWarning) for w in caught)
                 and n_iter < b.SETTINGS["logistic_regression"]["max_iter"])
    return pipe, {"сошлась": converged, "итераций": n_iter,
                  "признаков": int(pipe[-1].coef_.shape[1])}


def scores_of(pipe, df):
    return pipe.predict_proba(df[model_columns()])[:, 1]


def array_hash(x):
    return hashlib.sha256(np.round(np.asarray(x, dtype=float), 8).tobytes()).hexdigest()


# ---------------- 2. Сравнение ----------------
def _boot():
    return {"resamples": SETTINGS["bootstrap"]["resamples"], "seed": SETTINGS["bootstrap"]["seed"]}


def pti_compare(df, s_b, s_c, pair_filter):
    """ПТИ обеих моделей и 95-% интервал разницы (бутстреп по исполнителям). Пары у моделей одни и те же."""
    pb, pc = m.pairwise_by_artist(df, s_b, pair_filter=pair_filter), m.pairwise_by_artist(df, s_c, pair_filter=pair_filter)
    rb, rc = m.summarize(pb), m.summarize(pc)
    lo, hi = m.bootstrap_mean_by_artist(pc, pb, **_boot()) if len(pb) else (np.nan, np.nan)
    return rb, rc, lo, hi


def classification(valid, s, thr):
    pred = (s >= thr).astype(int)
    y = valid["hit"]
    return pred, {"ROC-AUC": roc_auc_score(y, s), "precision": precision_score(y, pred, zero_division=0),
                  "recall": recall_score(y, pred), "F1": f1_score(y, pred), "доля предсказанных хитов": pred.mean()}


def overall_table(valid, s_b, s_c, cls_b, cls_c):
    rows = []
    for flt, label, role in (("same_genre", "ПТИ на парах одного жанра", "основная"),
                             (None, "ПТИ на всех парах", "защитная"),
                             ("cross_genre", "ПТИ на парах разных жанров", "справочно")):
        rb, rc, lo, hi = pti_compare(valid, s_b, s_c, flt)
        rows.append({"показатель": label, "роль": role, BASE: rb["ПТИ"], CAND: rc["ПТИ"], "разница": rc["ПТИ"] - rb["ПТИ"],
                     "нижняя 2.5 %": lo, "верхняя 97.5 %": hi, "исполнителей": rb["исполнителей"], "пар": rb["пар"]})
        if flt == "same_genre":
            rows.append({"показатель": "ПТИ на парах одного жанра, доля по всем парам", "роль": "справочно",
                         BASE: rb["ПТИ по парам"], CAND: rc["ПТИ по парам"], "разница": rc["ПТИ по парам"] - rb["ПТИ по парам"],
                         "исполнителей": rb["исполнителей"], "пар": rb["пар"]})
    lo, hi, _ = b.bootstrap_diff(valid, roc_auc_score, s_c, s_b, "hit")
    for key, role in (("ROC-AUC", "защитная"), ("precision", "защитная"), ("recall", "справочно"), ("F1", "справочно"),
                      ("доля предсказанных хитов", "справочно")):
        row = {"показатель": key, "роль": role, BASE: cls_b[key], CAND: cls_c[key], "разница": cls_c[key] - cls_b[key]}
        if key == "ROC-AUC":
            row.update({"нижняя 2.5 %": lo, "верхняя 97.5 %": hi})
        rows.append(row)
    fb, rand, n_art = m.best_first(valid, s_b)
    fc, _, _ = m.best_first(valid, s_c)
    rows.append({"показатель": "лучший трек исполнителя поставлен первым", "роль": "диагностика",
                 BASE: fb, CAND: fc, "разница": fc - fb, "исполнителей": n_art})
    rows.append({"показатель": "то же при случайном выборе", "роль": "диагностика", BASE: rand, CAND: rand,
                 "исполнителей": n_art})
    return pd.DataFrame(rows)


def verdict(overall, fit_c):
    """Решение строго по правилу из experiment_plan.md."""
    row = overall.set_index("показатель")
    main = row.loc["ПТИ на парах одного жанра"]
    g = SETTINGS["guards"]
    checks = {
        f"прирост ПТИ одного жанра ≥ {SETTINGS['min_gain']}": bool(main["разница"] >= SETTINGS["min_gain"]),
        "нижняя граница интервала разницы > 0": bool(main["нижняя 2.5 %"] > 0),
        f"ПТИ на всех парах ≥ {g['ПТИ на всех парах']}": bool(row.loc["ПТИ на всех парах", CAND] >= g["ПТИ на всех парах"]),
        f"ROC-AUC ≥ {g['ROC-AUC']}": bool(row.loc["ROC-AUC", CAND] >= g["ROC-AUC"]),
        f"precision ≥ {g['precision']}": bool(row.loc["precision", CAND] >= g["precision"]),
    }
    confirmed = all(checks.values())
    if not fit_c["сошлась"]:
        decision = "проверить дополнительно"
    elif confirmed:
        decision = "включить"
    else:
        decision = "не включать"
    return checks, confirmed, decision


def segments_table(train, valid, s_b, s_c, pred_b, pred_c):
    masks = [x for x in a8.segment_masks(train, valid) if x[3] == "качество"]
    size = valid["track_genre"].map(train.groupby("track_genre").size())
    lim = SETTINGS["small_genre_train_tracks"]
    masks += [(f"жанры, где в train < {lim} треков", "размер жанра в train", size < lim, "качество"),
              (f"жанры, где в train ≥ {lim} треков", "размер жанра в train", size >= lim, "качество")]
    rows = []
    for name, group, mask, _ in masks:
        mask = np.asarray(mask)
        v, y = valid[mask], valid.loc[mask, "hit"]
        rb, rc, lo, hi = pti_compare(v, s_b[mask], s_c[mask], "same_genre")
        two = y.nunique() == 2
        rows.append({
            "сегмент": name, "группа": group, "треков": int(mask.sum()), "хитов": int(y.sum()),
            "исполнителей с парами": rb["исполнителей"], "пар одного жанра": rb["пар"],
            f"ПТИ одного жанра {BASE}": rb["ПТИ"], f"ПТИ одного жанра {CAND}": rc["ПТИ"],
            "разница ПТИ": rc["ПТИ"] - rb["ПТИ"], "нижняя 2.5 %": lo, "верхняя 97.5 %": hi,
            f"ROC-AUC {BASE}": roc_auc_score(y, s_b[mask]) if two else np.nan,
            f"ROC-AUC {CAND}": roc_auc_score(y, s_c[mask]) if two else np.nan,
            f"precision {BASE}": precision_score(y, pred_b[mask], zero_division=0) if pred_b[mask].sum() else np.nan,
            f"precision {CAND}": precision_score(y, pred_c[mask], zero_division=0) if pred_c[mask].sum() else np.nan,
            "мало данных": a8.is_small(int(mask.sum()), int(y.sum()), rb["исполнителей"]),
        })
    return pd.DataFrame(rows)


def genres_table(train, valid, s_b, s_c):
    """По каждому жанру: ПТИ на парах внутри жанра и ROC-AUC внутри жанра у обеих моделей."""
    k = a8.SETTINGS["within_genre_auc_min_class"]
    size = train.groupby("track_genre").size()
    rows = []
    for genre in sorted(valid["track_genre"].unique()):
        mask = (valid["track_genre"] == genre).to_numpy()
        v = valid[mask]
        pb, pc = m.summarize(m.pairwise_by_artist(v, s_b[mask])), m.summarize(m.pairwise_by_artist(v, s_c[mask]))
        hits = int(v["hit"].sum())
        ok = hits >= k and len(v) - hits >= k
        rows.append({"жанр": genre, "треков в train": int(size[genre]), "треков в validation": len(v), "хитов": hits,
                     "исполнителей с парами": pb["исполнителей"], "пар": pb["пар"],
                     f"ПТИ {BASE}": pb["ПТИ"], f"ПТИ {CAND}": pc["ПТИ"], "разница ПТИ": pc["ПТИ"] - pb["ПТИ"],
                     f"ROC-AUC {BASE}": roc_auc_score(v["hit"], s_b[mask]) if ok else np.nan,
                     f"ROC-AUC {CAND}": roc_auc_score(v["hit"], s_c[mask]) if ok else np.nan})
    return pd.DataFrame(rows)


def same_genre_pairs(valid, s_b, s_c):
    """Все пары одного исполнителя и одного жанра, которые входят в ПТИ, с результатом обеих моделей."""
    v = valid.assign(_b=s_b, _c=s_c, _song=valid["track_name"].map(m.song_key)).reset_index(drop=True)
    parts = []
    for _, g in v.groupby(["primary_artist", "track_genre"], sort=True):
        if len(g) < 2:
            continue
        p, k = g["popularity"].to_numpy(dtype=float), g["_song"].to_numpy(dtype=object)
        i, j = np.triu_indices(len(g), 1)
        keep = (np.abs(p[i] - p[j]) >= m.MIN_GAP) & (k[i] != k[j])
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        hi, lo = np.where(p[i] > p[j], i, j), np.where(p[i] > p[j], j, i)
        top, low = g.iloc[hi].reset_index(drop=True), g.iloc[lo].reset_index(drop=True)
        res = lambda col: np.where(top[col] > low[col], 1.0, np.where(top[col] == low[col], 0.5, 0.0))  # noqa: E731
        parts.append(pd.DataFrame({
            "исполнитель": top["primary_artist"], "жанр": top["track_genre"],
            "популярнее: трек": top["track_name"], "популярнее: track_id": top["track_id"],
            "популярнее: popularity": top["popularity"], "менее популярный: трек": low["track_name"],
            "менее популярный: popularity": low["popularity"],
            "оценки baseline (популярнее / менее)": [f"{x:.5f} / {y:.5f}" for x, y in zip(top["_b"], low["_b"])],
            "оценки кандидата (популярнее / менее)": [f"{x:.5f} / {y:.5f}" for x, y in zip(top["_c"], low["_c"])],
            "baseline угадал": res("_b"), "кандидат угадал": res("_c")}))
    return pd.concat(parts, ignore_index=True)


def pair_changes(pairs):
    groups = [("исправлено: baseline ошибся, кандидат угадал", (pairs["baseline угадал"] == 0) & (pairs["кандидат угадал"] == 1)),
              ("испорчено: baseline угадал, кандидат ошибся", (pairs["baseline угадал"] == 1) & (pairs["кандидат угадал"] == 0)),
              ("не изменилось: оба угадали", (pairs["baseline угадал"] == 1) & (pairs["кандидат угадал"] == 1)),
              ("не изменилось: оба ошиблись", (pairs["baseline угадал"] == 0) & (pairs["кандидат угадал"] == 0)),
              ("ничья хотя бы у одной модели", (pairs["baseline угадал"] == 0.5) | (pairs["кандидат угадал"] == 0.5))]
    counts = pd.DataFrame([(name, int(mask.sum())) for name, mask in groups], columns=["группа пар", "пар"])
    n = SETTINGS["examples_per_group"]
    # первые по track_id, не больше одной пары на исполнителя (иначе все примеры — пары одного и того же трека;
    # ограничение добавлено после первого запуска, см. experiment_log.md)
    examples = pd.concat([pairs[mask].sort_values(["популярнее: track_id", "менее популярный: трек"])
                          .drop_duplicates("исполнитель").head(n).assign(**{"группа": name})
                          for name, mask in groups[:4]], ignore_index=True)
    return counts, examples


# ---------------- Диагностика после запуска (не было в плане, на решение не влияет) ----------------
def cross_artist_same_genre(df, score, min_gap=m.MIN_GAP):
    """Доля угаданных пар треков разных основных исполнителей одного жанра (разница popularity ≥ min_gap).
    Ничья — 0,5. Считается по всем парам сразу. Возвращает (доля, число пар)."""
    correct, total = 0.0, 0
    for _, g in df.assign(_s=np.asarray(score, dtype=float)).groupby("track_genre", sort=True):
        p, s = g["popularity"].to_numpy(dtype=float), g["_s"].to_numpy()
        art = g["primary_artist"].to_numpy(dtype=object)
        i, j = np.triu_indices(len(g), 1)
        keep = (np.abs(p[i] - p[j]) >= min_gap) & (art[i] != art[j])
        i, j = i[keep], j[keep]
        hi, lo = np.where(p[i] > p[j], i, j), np.where(p[i] > p[j], j, i)
        correct += float((s[hi] > s[lo]).sum() + 0.5 * (s[hi] == s[lo]).sum())
        total += len(i)
    return correct / total, total


def posthoc_table(train, valid, scores):
    """Где у кандидата прирост: внутри исполнителя или между исполнителями, на train и на validation.
    На train оценки получены на тех же данных, на которых модель обучалась, поэтому там они завышены."""
    rows = []
    for split, df in (("train", train), ("validation", valid)):
        s_b, s_c = scores[split]
        rb = m.summarize(m.pairwise_by_artist(df, s_b, pair_filter="same_genre"))
        rc = m.summarize(m.pairwise_by_artist(df, s_c, pair_filter="same_genre"))
        xb, n = cross_artist_same_genre(df, s_b)
        xc, _ = cross_artist_same_genre(df, s_c)
        rows += [
            {"выборка": split, "пары одного жанра": "один исполнитель, ПТИ (среднее по исполнителям)",
             BASE: rb["ПТИ"], CAND: rc["ПТИ"], "разница": rc["ПТИ"] - rb["ПТИ"], "пар": rb["пар"]},
            {"выборка": split, "пары одного жанра": "один исполнитель, доля по всем парам",
             BASE: rb["ПТИ по парам"], CAND: rc["ПТИ по парам"], "разница": rc["ПТИ по парам"] - rb["ПТИ по парам"],
             "пар": rb["пар"]},
            {"выборка": split, "пары одного жанра": "разные исполнители, доля по всем парам",
             BASE: xb, CAND: xc, "разница": xc - xb, "пар": n}]
    return pd.DataFrame(rows)


def error_types(train, valid, pairs, pred_b, pred_c, nm_scores, thr_b, thr_c):
    """Типы ошибок из таксономии задания 8 у обеих моделей (на всех ответах validation, без отбора)."""
    y, pop = valid["hit"].to_numpy(), valid["popularity"].to_numpy()
    zone = (pop >= 45) & (pop <= 54)

    def counts(pred, wrong_pairs, nm, thr):
        fp, fn = (y == 0) & (pred == 1), (y == 1) & (pred == 0)
        per_genre = pd.Series(pred).groupby(valid["track_genre"].to_numpy()).mean()
        return [wrong_pairs, int(fp.sum()), int((fp & (pop == 0)).sum()), int(fn.sum()), int(((fp | fn) & zone).sum()),
                int(per_genre.isin([0, 1]).sum()), int((nm >= thr).sum())]

    names = ["M1 неверно упорядоченные пары одного жанра (ничья = 0,5)", "ложные хиты (FP), всего",
             "D1 ложные хиты с popularity = 0", "пропущенные хиты (FN), всего",
             "B1 ошибки классификации с popularity 45–54", "жанров, где всем трекам один ответ",
             "S1 записи «не музыка», названные хитом"]
    wb = float(len(pairs) - pairs["baseline угадал"].sum())
    wc = float(len(pairs) - pairs["кандидат угадал"].sum())
    cb = counts(pred_b, wb, nm_scores[0], thr_b)
    cc = counts(pred_c, wc, nm_scores[1], thr_c)
    denominators = [f"из {len(pairs)} пар", f"из {len(valid)} треков", "", f"из {int(y.sum())} хитов",
                    f"из {int(zone.sum())} треков в зоне", f"из {valid['track_genre'].nunique()} жанров",
                    f"из {len(nm_scores[0])} записей"]
    return pd.DataFrame({"тип": names, BASE: cb, CAND: cc, "изменение": np.subtract(cc, cb), "знаменатель": denominators})


# ---------------- 3. Запуск ----------------
def run(results_dir=RESULTS):
    os.makedirs(results_dir, exist_ok=True)
    out = lambda name: os.path.join(results_dir, name)  # noqa: E731
    save = lambda df, name: df.to_csv(out(name), index=False, lineterminator="\n")  # noqa: E731

    train, valid = b.load_data()
    prevalence = train["hit"].mean()
    pipe_b, fit_b = fit(baseline_pipeline(), train)
    pipe_c, fit_c = fit(candidate_pipeline(), train)
    thr_b = b.train_threshold(scores_of(pipe_b, train), prevalence)
    thr_c = b.train_threshold(scores_of(pipe_c, train), prevalence)
    s_b, s_c = scores_of(pipe_b, valid), scores_of(pipe_c, valid)
    pred_b, cls_b = classification(valid, s_b, thr_b)
    pred_c, cls_c = classification(valid, s_c, thr_c)

    # baseline совпадает с заданием 7: те же оценки (до 4 знаков, как они сохранены там)
    prev = pd.read_csv(os.path.join(HERE, "..", "zadanie-7-baseline", "results", "validation_predictions.csv"))
    same_order = bool((prev["track_id"].to_numpy() == valid["track_id"].to_numpy()).all())
    max_diff = float(np.abs(np.round(s_b, 4) - prev["score"].to_numpy()).max())

    overall = overall_table(valid, s_b, s_c, cls_b, cls_c)
    checks, confirmed, decision = verdict(overall, fit_c)
    save(overall.round(4), "comparison_overall.csv")
    save(segments_table(train, valid, s_b, s_c, pred_b, pred_c).round(4), "segments.csv")
    genres = genres_table(train, valid, s_b, s_c)
    save(genres.round(4), "genres.csv")

    pairs = same_genre_pairs(valid, s_b, s_c)
    counts, examples = pair_changes(pairs)
    save(counts, "pair_changes.csv")
    save(examples, "examples.csv")

    nm = a8.non_music_records()
    nm_scores = (scores_of(pipe_b, nm), scores_of(pipe_c, nm))
    save(error_types(train, valid, pairs, pred_b, pred_c, nm_scores, thr_b, thr_c), "error_types.csv")

    posthoc = posthoc_table(train, valid, {"train": (scores_of(pipe_b, train), scores_of(pipe_c, train)),
                                           "validation": (s_b, s_c)})
    save(posthoc.round(4), "posthoc_diagnostics.csv")

    cols = ["track_id", "artists", "track_name", "track_genre", "popularity", "hit"]
    save(valid[cols].assign(score=np.round(s_b, 4), pred=pred_b), "validation_baseline.csv")
    save(valid[cols].assign(score=np.round(s_c, 4), pred=pred_c), "validation_candidate.csv")

    g_ok = genres.dropna(subset=["разница ПТИ"])
    small = g_ok["треков в train"] < SETTINGS["small_genre_train_tracks"]
    summary = {
        "эксперимент": "E01", "H1 подтверждена": confirmed, "решение": decision, "условия": checks,
        "обучение": {BASE: fit_b, CAND: fit_c},
        "порог по train": {BASE: round(thr_b, 4), CAND: round(thr_c, 4)},
        "baseline совпадает с заданием 7": {"порядок треков тот же": same_order,
                                            "наибольшее расхождение оценки (4 знака)": max_diff},
        "по жанрам (ПТИ на парах внутри жанра)": {
            "жанров с парами": int(len(g_ok)),
            "ПТИ выросла": int((g_ok["разница ПТИ"] > 0).sum()),
            "ПТИ упала": int((g_ok["разница ПТИ"] < 0).sum()),
            "без изменений": int((g_ok["разница ПТИ"] == 0).sum()),
            "медиана разницы": round(float(g_ok["разница ПТИ"].median()), 4),
            f"медиана разницы в жанрах, где в train < {SETTINGS['small_genre_train_tracks']} треков":
                round(float(g_ok.loc[small, "разница ПТИ"].median()), 4) if small.any() else None,
            "жанров с ROC-AUC внутри жанра < 0,5": {
                BASE: int((genres[f"ROC-AUC {BASE}"] < 0.5).sum()), CAND: int((genres[f"ROC-AUC {CAND}"] < 0.5).sum())},
            "медиана ROC-AUC внутри жанра": {
                BASE: round(float(genres[f"ROC-AUC {BASE}"].median()), 4), CAND: round(float(genres[f"ROC-AUC {CAND}"].median()), 4)},
        },
        "контрольные хеши оценок validation": {BASE: array_hash(s_b), CAND: array_hash(s_c)},
    }
    with open(out("summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=lambda x: round(float(x), 4))

    settings = dict(SETTINGS, data_sha256=b.sha256_file(b.DATA), baseline_settings_hash=b.params_hash(b.SETTINGS),
                    train_rows=len(train), validation_rows=len(valid), train_genres=int(train["track_genre"].nunique()),
                    params_hash=b.params_hash(SETTINGS))
    with open(out("settings.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    with open(out("environment.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                   "numpy": np.__version__, "scipy": scipy.__version__}, f, indent=2)
    names = sorted(f for f in os.listdir(results_dir) if f not in ("files_sha256.txt", "run_output.txt"))
    with open(out("files_sha256.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{b.sha256_file(out(n))}  {n}\n" for n in names)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"train: {len(train)}, validation: {len(valid)}, жанров в train: {train['track_genre'].nunique()}")
    print("обучение:", json.dumps({BASE: fit_b, CAND: fit_c}, ensure_ascii=False))
    print(f"baseline совпадает с заданием 7: порядок {same_order}, наибольшее расхождение {max_diff}")
    print()
    print(overall.round(4).to_string(index=False))
    print()
    print(json.dumps(checks, ensure_ascii=False, indent=1))
    print(f"H1 подтверждена: {confirmed}; решение: {decision}")
    print()
    print(counts.to_string(index=False))
    print()
    print(pd.read_csv(out("error_types.csv")).to_string(index=False))
    print()
    print(json.dumps(summary["по жанрам (ПТИ на парах внутри жанра)"], ensure_ascii=False, indent=1,
                     default=lambda x: round(float(x), 4)))
    print("\nДиагностика после запуска (на решение не влияет):")
    print(posthoc.round(4).to_string(index=False))
    print("\nХеш настроек:", settings["params_hash"])
    return summary


if __name__ == "__main__":
    run()
