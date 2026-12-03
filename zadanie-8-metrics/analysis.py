"""Задание 8: метрики по спецификации, сегменты, матрица ошибок, таксономия ошибок, специальные тесты.

Запуск из папки задания:  python analysis.py
Вход — набор 1.1 (задание 6) и модели baseline (задание 7), те же настройки и тот же порог.
Test не используется: строки test отбрасываются в baseline.load_data, а исключённые записи «не музыка»
берутся только у исполнителей train и validation.
Результаты — в results/ (список файлов и контрольные суммы — results/files_sha256.txt).
"""
import json
import os
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import norm, spearmanr
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, precision_score, recall_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-7-baseline"))
sys.path.insert(0, os.path.join(HERE, "..", "zadanie-6-annotation"))

import baseline as b  # noqa: E402
import metrics as m  # noqa: E402

RESULTS = os.path.join(HERE, "results")

SETTINGS = {
    "spec": "metric_spec.md (закоммичена до расчёта)",
    "main_metric": "ПТИ — попарная точность внутри исполнителя, среднее по исполнителям",
    "min_gap": m.MIN_GAP,
    "alpha_threshold_pti": 0.60,
    "guard_same_genre_pti": 0.55,
    "guard_roc_auc_max_drop": 0.01,
    "baseline_settings_hash": b.params_hash(b.SETTINGS),
    "main_models": [b.C3, b.R3],
    "bootstrap": {"resamples": 500, "seed": 42, "unit": "основной исполнитель"},
    "genre_groups_by_train_hit_share": {"редкие хиты": [0, 0.10], "средние": [0.10, 0.50], "частые хиты": [0.50, 1.01]},
    "small_segment": "треков < 300, или хитов < 30, или исполнителей < 30",
    "within_genre_auc_min_class": 10,
    "genre_signs_min_tracks": 200,
    "genre_signs_min_abs_rho": 0.10,
    "examples_per_type": 3,
}


def out(name):
    return os.path.join(RESULTS, name)


def save(df, name, index=False):
    df.to_csv(out(name), index=index, lineterminator="\n")


# ---------------- вспомогательные ----------------
def boot_auc(df, score, resamples=500, seed=42):
    """95-% интервал ROC-AUC бутстрепом по основным исполнителям."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(df["primary_artist"].to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    y, s, vals = df["hit"].to_numpy(), np.asarray(score), []
    for _ in range(resamples):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], s[idx]))
    if not vals:
        return np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def is_small(n, hits, artists):
    return bool(n < 300 or hits < 30 or artists < 30)


# ---------------- 1. главная метрика и интервалы ----------------
def main_metric(valid, score_by_model):
    rows, per = [], {}
    for name, s in score_by_model.items():
        for flt, label in ((None, "все пары"), ("same_genre", "пары одного жанра"), ("cross_genre", "пары разных жанров")):
            p = m.pairwise_by_artist(valid, s, pair_filter=flt)
            per[(name, label)] = p
            res = m.summarize(p)
            lo, hi = m.bootstrap_mean_by_artist(p, **_boot())
            rows.append({"модель": name, "пары": label, **res, "нижняя 2.5 %": lo, "верхняя 97.5 %": hi})
    return pd.DataFrame(rows), per


def _boot():
    return {"resamples": SETTINGS["bootstrap"]["resamples"], "seed": SETTINGS["bootstrap"]["seed"]}


def pti_intervals(per, pairs):
    rows = []
    for a, b_, label in pairs:
        for flt in ("все пары", "пары одного жанра"):
            pa, pb = per[(a, flt)], per[(b_, flt)]
            lo, hi = m.bootstrap_mean_by_artist(pa, pb, **_boot())
            rows.append({"сравнение": label, "пары": flt, "разница ПТИ": pa["пти"].mean() - pb["пти"].mean(),
                         "нижняя 2.5 %": lo, "верхняя 97.5 %": hi})
    return pd.DataFrame(rows)


# ---------------- 2. сегменты ----------------
def segment_masks(train, valid):
    rate = train.groupby("track_genre")["hit"].mean()
    vr = valid["track_genre"].map(rate)
    dur = valid["duration_ms"] / 60000
    size = valid.groupby("primary_artist")["track_id"].transform("size")
    g = SETTINGS["genre_groups_by_train_hit_share"]
    q = "качество"
    d = "диагностика: срез по целевой переменной"
    return [
        ("все треки", "всё", np.ones(len(valid), bool), q),
        ("жанры с редкими хитами (< 10 % в train)", "группа жанров", vr.between(*g["редкие хиты"], inclusive="left"), q),
        ("жанры со средней долей хитов (10–50 %)", "группа жанров", vr.between(*g["средние"], inclusive="left"), q),
        ("жанры с частыми хитами (≥ 50 %)", "группа жанров", vr.between(*g["частые хиты"], inclusive="left"), q),
        ("песня", "тип записи", valid["record_type"] == "песня", q),
        ("версия", "тип записи", valid["record_type"] == "версия", q),
        ("короче 2 минут", "длительность", dur < 2, q),
        ("2–6 минут", "длительность", (dur >= 2) & (dur <= 6), q),
        ("длиннее 6 минут", "длительность", dur > 6, q),
        ("explicit", "explicit", valid["explicit"].astype(bool), q),
        ("не explicit", "explicit", ~valid["explicit"].astype(bool), q),
        ("у исполнителя 1 трек", "треков исполнителя в validation", size == 1, q),
        ("у исполнителя 2–9 треков", "треков исполнителя в validation", size.between(2, 9), q),
        ("у исполнителя 10 и больше треков", "треков исполнителя в validation", size >= 10, q),
        ("popularity = 0", "popularity", valid["popularity"] == 0, d),
        ("popularity 1–44", "popularity", valid["popularity"].between(1, 44), d),
        ("popularity 45–54 (у порога)", "popularity", valid["popularity"].between(45, 54), d),
        ("popularity ≥ 55", "popularity", valid["popularity"] >= 55, d),
    ]


def segments_table(train, valid, s_c3, s_c1, pred, r3):
    rows = []
    for name, group, mask, kind in segment_masks(train, valid):
        mask = np.asarray(mask)
        v = valid[mask]
        y, s, p = v["hit"].to_numpy(), s_c3[mask], pred[mask]
        both = len(np.unique(y)) == 2
        lo, hi = boot_auc(v, s, **_boot()) if both and kind == "качество" else (np.nan, np.nan)
        per = m.pairwise_by_artist(v, s)
        pti = m.summarize(per)
        p_lo, p_hi = m.bootstrap_mean_by_artist(per, **_boot()) if len(per) else (np.nan, np.nan)
        n_art = v["primary_artist"].nunique()
        rows.append({
            "сегмент": name, "признак": group, "тип": kind, "треков": int(mask.sum()), "исполнителей": n_art,
            "хитов": int(y.sum()), "доля хитов": y.mean(),
            "ROC-AUC C3": roc_auc_score(y, s) if both else np.nan, "ROC-AUC C3 нижняя": lo, "ROC-AUC C3 верхняя": hi,
            "ROC-AUC C1": roc_auc_score(y, s_c1[mask]) if both else np.nan,
            "precision": precision_score(y, p, zero_division=0) if p.sum() else np.nan,
            "recall": recall_score(y, p, zero_division=0) if y.sum() else np.nan,
            "F1": f1_score(y, p, zero_division=0) if y.sum() else np.nan,
            "доля предсказанных хитов": p.mean(),
            "MAE R3": mean_absolute_error(v["popularity"], r3[mask]),
            "ПТИ C3": pti["ПТИ"], "ПТИ C3 нижняя": p_lo, "ПТИ C3 верхняя": p_hi,
            "исполнителей с парами": pti["исполнителей"], "пар": pti["пар"],
            "мало данных": is_small(int(mask.sum()), int(y.sum()), n_art),
        })
    return pd.DataFrame(rows)


def confusion_tables(train, valid, pred):
    rows = []
    for name, group, mask, kind in segment_masks(train, valid)[:4]:
        mask = np.asarray(mask)
        tn, fp, fn, tp = confusion_matrix(valid.loc[mask, "hit"], pred[mask], labels=[0, 1]).ravel()
        rows.append({"сегмент": name, "TP верный хит": tp, "FP ложный хит": fp, "FN пропущенный хит": fn,
                     "TN верный «не хит»": tn, "всего": int(mask.sum())})
    return pd.DataFrame(rows)


def within_genre(valid, s_c3, pred):
    k = SETTINGS["within_genre_auc_min_class"]
    rows = []
    for genre, g in valid.assign(score=s_c3, pred=pred).groupby("track_genre", sort=True):
        hits = int(g["hit"].sum())
        ok = hits >= k and len(g) - hits >= k
        rows.append({"жанр": genre, "треков": len(g), "хитов": hits, "доля хитов": hits / len(g),
                     "ROC-AUC C3 внутри жанра": roc_auc_score(g["hit"], g["score"]) if ok else np.nan,
                     "разброс оценки C3 (ст. откл.)": g["score"].std(ddof=0),
                     "доля предсказанных хитов": g["pred"].mean()})
    return pd.DataFrame(rows)


# ---------------- 3. специальные тесты (не входят в знаменатели validation) ----------------
def non_music_records():
    """Записи «не музыка», исключённые в задании 6, у исполнителей train и validation (test не трогаю)."""
    import prepare_data as p
    _, excluded, _, _ = p.prepare(p.load_raw())
    excluded = excluded.assign(split=excluded["primary_artist"].map(p.split_of))
    return excluded[excluded["split"].isin(["train", "validation"])].sort_values("track_id").reset_index(drop=True)


def special_tests(train, valid, model_cols, fit_c3, threshold):
    rows, examples = [], []

    # S1. записи «не музыка»: модель для них не обучалась, сервис должен отказать
    nm = non_music_records()
    s_nm = fit_c3.predict_proba(nm[model_cols])[:, 1]
    flagged = int((s_nm >= threshold).sum())
    rows.append({"тест": "S1 запись «не музыка» получает прогноз без отказа", "проверено": len(nm),
                 "нарушений": len(nm), "из них отмечено «потенциальный хит»": flagged,
                 "ожидание по Т4": "отказ на каждой записи",
                 "результат": "не пройден по устройству: шага отказа у baseline нет; измерено только, "
                              "сколько записей названо хитом"})
    top = nm.assign(score=s_nm).sort_values(["score", "track_id"], ascending=[False, True]).head(
        SETTINGS["examples_per_type"])
    for _, r in top.iterrows():
        examples.append(("S1 «не музыка» с прогнозом", r["artists"], r["track_name"], r["track_genre"],
                         r["popularity"], round(r["score"], 4), "запись исключена правилом 1.2, но модель её оценивает"))

    # S2. жанр, которого нет в train
    unk = valid.sample(200, random_state=42).assign(track_genre="жанр, которого нет в train")
    s_unk = fit_c3.predict_proba(unk[model_cols])[:, 1]
    rows.append({"тест": "S2 неизвестный жанр: прогноз без пометки", "проверено": len(unk), "нарушений": len(unk),
                 "из них отмечено «потенциальный хит»": int((s_unk >= threshold).sum()),
                 "ожидание по Т4": "прогноз с пометкой «жанр не знаком модели»",
                 "результат": "не пройден по устройству: кодировщик молча игнорирует неизвестный жанр"})

    # S3. неверный ввод: модель должна отказать, а не молча посчитать
    base = valid.head(1)[model_cols]
    cases = [("пропуск в danceability", "danceability", np.nan), ("текст вместо числа в tempo", "tempo", "abc"),
             ("danceability = 5 (шкала 0–1)", "danceability", 5.0), ("tempo = −10", "tempo", -10.0)]
    rejected = 0
    for label, col, val in cases:
        x = base.copy().astype(object)
        x[col] = val
        try:
            fit_c3.predict_proba(x)
            status = "посчитано молча"
        except (ValueError, TypeError):
            status = "ошибка (отказ)"
            rejected += 1
        examples.append(("S3 неверный ввод", "", label, "", "", "", status))
    rows.append({"тест": "S3 неверный ввод", "проверено": len(cases), "нарушений": len(cases) - rejected,
                 "из них отмечено «потенциальный хит»": np.nan,
                 "ожидание по Т4": "отказ на всех 4",
                 "результат": f"отклонено {rejected} из {len(cases)}: только там, где упала библиотека; "
                              f"проверки диапазонов нет"})
    return pd.DataFrame(rows), examples


# ---------------- 4. причины: факты для таксономии ----------------
def zero_twins(valid):
    """popularity = 0, а у того же исполнителя есть та же песня (другой релиз) с popularity > 0."""
    song = valid["track_name"].map(m.song_key)
    key = pd.MultiIndex.from_arrays([valid["primary_artist"], song])
    positive = set(key[(valid["popularity"] > 0).to_numpy()])
    return np.array([(valid["popularity"].iat[i] == 0) and (k in positive) for i, k in enumerate(key)])


def pairs_with(valid, flag):
    """Сколько пар ПТИ (все пары) затрагивают хотя бы один трек с флагом."""
    hit, total = 0, 0
    d = valid.assign(_f=flag, _song=valid["track_name"].map(m.song_key))
    for _, g in d.groupby("primary_artist"):
        if len(g) < 2:
            continue
        p, k, f = g["popularity"].to_numpy(), g["_song"].to_numpy(), g["_f"].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        keep = (np.abs(p[i] - p[j]) >= m.MIN_GAP) & (k[i] != k[j])
        total += int(keep.sum())
        hit += int((keep & (f[i] | f[j])).sum())
    return hit, total


def zero_popularity_facts(valid, pred, s_c3):
    v = valid.assign(pred=pred)
    zero = v[v["popularity"] == 0]
    twins = zero_twins(valid)
    by_genre = v.groupby("track_genre")["popularity"].apply(lambda s: (s == 0).mean()).sort_values(ascending=False)
    top10 = by_genre.head(10).index
    fp = (v["hit"] == 0) & (v["pred"] == 1)
    in_pairs, total_pairs = pairs_with(valid, twins)
    keep = ~twins
    nz = (valid["popularity"] > 0).to_numpy()
    # среди пар одного жанра: как часто у менее популярного трека ноль — во всех парах и в неверно упорядоченных
    zero_low_all = zero_low_bad = n_all = n_bad = 0
    d = valid.assign(_s=s_c3, _song=valid["track_name"].map(m.song_key))
    for _, g in d.groupby(["primary_artist", "track_genre"]):
        if len(g) < 2:
            continue
        p, s, k = g["popularity"].to_numpy(), g["_s"].to_numpy(), g["_song"].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        ok = (np.abs(p[i] - p[j]) >= m.MIN_GAP) & (k[i] != k[j])
        low = np.minimum(p[i], p[j])
        s_hi = np.where(p[i] > p[j], s[i], s[j])
        s_lo = np.where(p[i] > p[j], s[j], s[i])
        bad = ok & (s_hi < s_lo)
        n_all, n_bad = n_all + int(ok.sum()), n_bad + int(bad.sum())
        zero_low_all += int((ok & (low == 0)).sum())
        zero_low_bad += int((bad & (low == 0)).sum())
    return {
        "доля пар одного жанра, где у менее популярного трека popularity = 0": zero_low_all / n_all,
        "та же доля среди неверно упорядоченных пар одного жанра": zero_low_bad / n_bad,
        "ПТИ C3 без всех треков с popularity = 0 (диагностика)": m.pairwise_accuracy(valid[nz], s_c3[nz])["ПТИ"],
        "ПТИ C3 на парах одного жанра без всех треков с popularity = 0 (диагностика)": m.pairwise_accuracy(
            valid[nz], s_c3[nz], pair_filter="same_genre")["ПТИ"],
        "треков с popularity = 0": len(zero),
        "из них есть та же песня того же исполнителя с popularity > 0": int(twins.sum()),
        "пар ПТИ, где участвует такой трек": in_pairs,
        "всего пар ПТИ": total_pairs,
        "ПТИ C3 без таких треков (диагностика, правило не меняется)": m.pairwise_accuracy(valid[keep], s_c3[keep])["ПТИ"],
        "ПТИ C3 на парах одного жанра без таких треков (диагностика)": m.pairwise_accuracy(
            valid[keep], s_c3[keep], pair_filter="same_genre")["ПТИ"],
        "ложных хитов": int(fp.sum()),
        "ложных хитов с popularity = 0": int((fp & (v["popularity"] == 0)).sum()),
        "доля нулей, приходящаяся на 10 жанров с наибольшей долей нулей": float(
            zero["track_genre"].isin(top10).mean()),
        "10 жанров с наибольшей долей нулей": ", ".join(f"{g} {by_genre[g]:.0%}" for g in top10),
    }


def threshold_zone_facts(valid, pred, r3):
    v = valid.assign(pred=pred, err=np.abs(r3 - valid["popularity"]))
    errors = v["hit"] != v["pred"]
    zone = v["popularity"].between(45, 54)
    return {
        "всего ошибок классификации": int(errors.sum()),
        "ошибок у порога (popularity 45–54)": int((errors & zone).sum()),
        "медиана |ошибки R3| у ошибок у порога": float(v.loc[errors & zone, "err"].median()),
        "медиана |ошибки R3| у остальных ошибок": float(v.loc[errors & ~zone, "err"].median()),
        "медиана |ошибки R3| у всех треков": float(v["err"].median()),
        "доля ошибок у порога, где R3 ошибся не больше чем на 10 пунктов": float(
            (v.loc[errors & zone, "err"] <= 10).mean()),
    }


def artist_facts(valid):
    """Какая доля разброса popularity приходится на исполнителя и на жанр (η², только исполнители с ≥ 2 треками).
    Для групп из 2–3 треков η² завышена, поэтому это верхняя оценка."""
    v = valid[valid.groupby("primary_artist")["track_id"].transform("size") >= 2]
    total = ((v["popularity"] - v["popularity"].mean()) ** 2).sum()

    def eta2(col):
        means = v.groupby(col)["popularity"].transform("mean")
        return float(((means - v["popularity"].mean()) ** 2).sum() / total)

    return {"треков (исполнители с ≥ 2 треками)": len(v), "исполнителей": int(v["primary_artist"].nunique()),
            "η² popularity по исполнителю": eta2("primary_artist"), "η² popularity по жанру": eta2("track_genre")}


def best_first_facts(valid, by_model):
    out = {}
    for name in (b.C1, b.C2, b.C3, b.R3):
        hit, rand, n = m.best_first(valid, by_model[name])
        out[name] = {"доля исполнителей, где первым стоит лучший трек": hit, "при случайном выборе": rand,
                     "исполнителей": n}
    return out


def lofi_facts(valid):
    title = valid["track_name"].str.lower()
    lofi = title.str.contains(r"\blo-?fi\b", regex=True)
    return {"треков со словом lofi в названии": int(lofi.sum()),
            "из них размечено «песня»": int((lofi & (valid["record_type"] == "песня")).sum())}


def genre_feature_signs(train):
    """Совпадает ли знак связи аудиопризнака с популярностью в разных жанрах (Спирмен, только train)."""
    feats = [f for f in b.SETTINGS["audio_features"] if f not in ("key", "mode", "time_signature", "explicit")]
    big = train.groupby("track_genre").filter(lambda g: len(g) >= SETTINGS["genre_signs_min_tracks"])
    thr = SETTINGS["genre_signs_min_abs_rho"]
    # вариант «внутри исполнителя»: признак и popularity минус их средние у исполнителя в этом жанре
    # (только исполнители с ≥ 2 треками в жанре). Так убирается вклад того, какие исполнители попали в жанр
    multi = big[big.groupby(["track_genre", "primary_artist"])["track_id"].transform("size") >= 2]
    keys = ["track_genre", "primary_artist"]
    dm = multi.assign(**{c: multi[c] - multi.groupby(keys)[c].transform("mean") for c in feats + ["popularity"]})
    dm = dm.groupby("track_genre").filter(lambda g: len(g) >= 100)
    # сколько жанров с |ρ| ≥ thr в одну сторону получилось бы случайно (нормальное приближение, без учёта
    # зависимости треков; для варианта «внутри исполнителя» n уменьшено на число исполнителей)
    n_raw = big.groupby("track_genre").size()
    n_dm = dm.groupby("track_genre").size() - dm.groupby("track_genre")["primary_artist"].nunique()
    chance_raw = float(norm.sf(thr * np.sqrt(n_raw - 1)).sum())
    chance_dm = float(norm.sf(thr * np.sqrt(n_dm - 1)).sum())
    # связь внутри исполнителя по всему train (исполнители с ≥ 2 треками)
    m2 = train[train.groupby("primary_artist")["track_id"].transform("size") >= 2]
    d2 = m2.assign(**{c: m2[c] - m2.groupby("primary_artist")[c].transform("mean") for c in feats + ["popularity"]})
    rows = []
    for f in feats:
        overall = spearmanr(train[f], train["popularity"]).statistic
        rhos = big.groupby("track_genre").apply(lambda g: spearmanr(g[f], g["popularity"]).statistic,
                                                include_groups=False).dropna()
        within = dm.groupby("track_genre").apply(lambda g: spearmanr(g[f], g["popularity"]).statistic,
                                                 include_groups=False).dropna()
        pos, neg = int((rhos >= thr).sum()), int((rhos <= -thr).sum())
        wpos, wneg = int((within >= thr).sum()), int((within <= -thr).sum())
        rows.append({"признак": f, "ρ по всему train": overall,
                     "ρ внутри исполнителя по всему train": spearmanr(d2[f], d2["popularity"]).statistic,
                     "жанров": len(rhos), "случайно ожидается жанров на сторону": chance_raw,
                     f"жанров с ρ ≥ {thr}": pos, f"жанров с ρ ≤ −{thr}": neg,
                     "в разных жанрах заметная связь разного знака": bool(pos and neg),
                     "внутри исполнителя: жанров": len(within),
                     "внутри исполнителя: случайно ожидается на сторону": chance_dm,
                     f"внутри исполнителя: ρ ≥ {thr}": wpos, f"внутри исполнителя: ρ ≤ −{thr}": wneg})
    return pd.DataFrame(rows)


def taxonomy_examples(valid, s_c3, pred, r3):
    n = SETTINGS["examples_per_type"]
    v = valid.assign(score=np.round(s_c3, 4), pred=pred, r3=np.round(r3, 1), song=valid["track_name"].map(m.song_key))
    ex = []
    # M1: пары одного исполнителя и жанра с наибольшей разницей popularity, где C3 ошибся в порядке
    pairs = []
    for (artist, genre), g in v.groupby(["primary_artist", "track_genre"], sort=True):
        if len(g) < 2:
            continue
        g = g.reset_index(drop=True)
        p, s, k = g["popularity"].to_numpy(), g["score"].to_numpy(), g["song"].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        hi_i = np.where(p[i] > p[j], i, j)
        lo_i = np.where(p[i] > p[j], j, i)
        # только пары, где у обоих треков popularity > 0: нули — отдельный тип ошибки (D1, ошибка данных)
        bad = (np.abs(p[i] - p[j]) >= m.MIN_GAP) & (k[i] != k[j]) & (s[hi_i] < s[lo_i]) & (p[i] > 0) & (p[j] > 0)
        for a, c in zip(hi_i[bad], lo_i[bad]):
            pairs.append((p[a] - p[c], g.loc[a, "track_id"], artist, genre, g.loc[a], g.loc[c]))
    # порядок по track_id более популярного трека — без отбора по удобству. Сортировка по наибольшей разнице
    # вытаскивает копии релизов с popularity 0–1 (ошибки данных, см. D1), поэтому она здесь не используется
    pairs.sort(key=lambda t: (t[1], -t[0]))
    seen = set()
    for gap, _, artist, genre, hi_, lo_ in pairs:
        if artist in seen:
            continue
        seen.add(artist)
        ex.append(("M1 неверный порядок внутри исполнителя и жанра (оба трека с popularity > 0)", artist,
                   f"{hi_['track_name']} ({hi_['popularity']}) vs {lo_['track_name']} ({lo_['popularity']})", genre,
                   f"{hi_['popularity']} / {lo_['popularity']}", f"{hi_['score']} / {lo_['score']}",
                   "более популярный трек получил оценку ниже"))
        if len(seen) == n:
            break
    # D1: ложные хиты с popularity = 0 — самые уверенные
    fp0 = v[(v["hit"] == 0) & (v["pred"] == 1) & (v["popularity"] == 0)].sort_values(
        ["score", "track_id"], ascending=[False, True]).head(n)
    for _, r in fp0.iterrows():
        ex.append(("D1 ложный хит с popularity = 0", r["artists"], r["track_name"], r["track_genre"], r["popularity"],
                   r["score"], "уверенный «хит» при нулевой популярности"))
    # B1: ошибки у порога — первые по track_id (без отбора по удобству)
    zone = v[(v["hit"] != v["pred"]) & v["popularity"].between(45, 54)].sort_values("track_id").head(n)
    for _, r in zone.iterrows():
        ex.append(("B1 ошибка у порога 50", r["artists"], r["track_name"], r["track_genre"], r["popularity"],
                   r["score"], f"прогноз регрессии R3: {r['r3']}"))
    # A1: переработки Lofi, размеченные как «песня» — первые по track_id
    lofi = v[v["track_name"].str.lower().str.contains(r"\blo-?fi\b", regex=True) & (v["record_type"] == "песня")]
    for _, r in lofi.sort_values("track_id").head(n).iterrows():
        ex.append(("A1 версия, размеченная как «песня»", r["artists"], r["track_name"], r["track_genre"],
                   r["popularity"], r["score"], "правило типа записи не распознаёт Lofi"))
    return ex


def run(results_dir=RESULTS):
    global RESULTS
    RESULTS = results_dir
    os.makedirs(results_dir, exist_ok=True)
    train, valid = b.load_data()
    prevalence = train["hit"].mean()

    scores = b.classification_scores(train, valid)
    reg = b.regression_predictions(train, valid)
    thr = {k: b.train_threshold(v[0], prevalence) for k, v in scores.items()}
    s_c3, s_c1 = scores[b.C3][1], scores[b.C1][1]
    pred = (s_c3 >= thr[b.C3]).astype(int)
    r3 = reg[b.R3]

    # главная метрика по всем моделям задания 7
    by_model = {**{k: v[1] for k, v in scores.items()}, b.R0: reg[b.R0], b.R1: reg[b.R1], b.R2: reg[b.R2], b.R3: r3}
    main, per = main_metric(valid, by_model)
    save(main.round(4), "main_metric.csv")
    intervals = pti_intervals(per, [(b.C3, b.C1, "C3 − C1: что аудио даёт поверх жанра"),
                                    (b.C3, b.C2, "C3 − C2: что жанр даёт поверх аудио"),
                                    (b.R3, b.C3, "R3 − C3: регрессия против классификации")])
    save(intervals.round(4), "pti_intervals.csv")

    # приёмка alpha (для baseline: проходит ли он сам)
    row = main.set_index(["модель", "пары"])
    pti_all, pti_same = row.loc[(b.C3, "все пары")], row.loc[(b.C3, "пары одного жанра")]
    auc = roc_auc_score(valid["hit"], s_c3)
    prec = precision_score(valid["hit"], pred)
    special, special_examples = special_tests(
        train, valid, b.SETTINGS["audio_features"] + [b.SETTINGS["genre_feature"]], fit_c3(train), thr[b.C3])
    nm_violations = int(special.loc[0, "нарушений"])
    acceptance = pd.DataFrame([
        ("ПТИ (главная)", round(pti_all["ПТИ"], 4), "≥ 0,60 и нижняя граница > 0,5",
         "да" if (pti_all["ПТИ"] >= SETTINGS["alpha_threshold_pti"] and pti_all["нижняя 2.5 %"] > 0.5) else "нет"),
        ("ПТИ на парах одного жанра", round(pti_same["ПТИ"], 4), "≥ 0,55",
         "да" if (pti_same["ПТИ"] >= SETTINGS["guard_same_genre_pti"]) else "нет"),
        ("ROC-AUC «хит»", round(auc, 4), "не ниже C3 − 0,01", "не проверяется: это сам baseline, точка отсчёта"),
        ("precision «потенциальный хит»", round(prec, 4), "не ниже C3", "не проверяется: это сам baseline"),
        ("MAE R3", round(mean_absolute_error(valid["popularity"], r3), 4), "не хуже R3",
         "не проверяется: это сам baseline"),
        ("«не музыка» с прогнозом без отказа", nm_violations, "0 — недопустимая ошибка",
         "нет (шага отказа у baseline нет по устройству)" if nm_violations else "да"),
    ], columns=["условие", "значение у baseline C3", "порог", "выполнено"])
    save(acceptance, "acceptance.csv")

    save(confusion_tables(train, valid, pred), "confusion_matrix.csv")
    seg = segments_table(train, valid, s_c3, s_c1, pred, r3)
    save(seg.round(4), "segments.csv")
    wg = within_genre(valid, s_c3, pred)
    save(wg.round(4), "genres_within.csv")
    signs = genre_feature_signs(train)
    save(signs.round(4), "genre_feature_signs.csv")
    save(special, "special_tests.csv")

    errors = valid["hit"].to_numpy() != pred
    uniform_genres = wg.loc[wg["доля предсказанных хитов"].isin([0, 1]), "жанр"]
    in_uniform = valid["track_genre"].isin(uniform_genres).to_numpy()
    auc_ok = wg["ROC-AUC C3 внутри жанра"].dropna()
    facts = {
        "внутри жанра": {
            "жанров в validation": len(wg),
            "жанров, где всем трекам один ответ": int(len(uniform_genres)),
            "ошибок классификации в таких жанрах": int((errors & in_uniform).sum()),
            "всего ошибок классификации": int(errors.sum()),
            "жанров, где можно посчитать ROC-AUC внутри жанра": int(len(auc_ok)),
            "медиана ROC-AUC C3 внутри жанра": float(auc_ok.median()),
            "жанров с ROC-AUC внутри жанра < 0,55": int((auc_ok < 0.55).sum()),
            "жанров с ROC-AUC внутри жанра < 0,5": int((auc_ok < 0.5).sum()),
            "жанров с ROC-AUC внутри жанра < 0,3": int((auc_ok < 0.3).sum()),
            "медиана ст. отклонения оценки C3 внутри жанра": float(wg["разброс оценки C3 (ст. откл.)"].median()),
            "жанров вне трёх групп (нет в train)": int(valid["track_genre"].map(
                train.groupby("track_genre")["hit"].mean()).isna().sum()),
        },
        "лучший трек первым (диагностика после ревью)": best_first_facts(valid, by_model),
        "нулевая популярность": zero_popularity_facts(valid, pred, s_c3),
        "граница 50": threshold_zone_facts(valid, pred, r3),
        "исполнитель": artist_facts(valid),
        "разметка версий": lofi_facts(valid),
    }
    with open(out("taxonomy_facts.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(facts, f, ensure_ascii=False, indent=2, default=lambda x: round(float(x), 4))

    ex = taxonomy_examples(valid, s_c3, pred, r3) + special_examples
    save(pd.DataFrame(ex, columns=["тип", "исполнитель", "трек", "жанр", "popularity", "оценка C3", "наблюдение"]),
         "examples.csv")

    settings = dict(SETTINGS, data_sha256=b.sha256_file(b.DATA), train_rows=len(train), validation_rows=len(valid),
                    threshold_c3=round(thr[b.C3], 4), params_hash=b.params_hash(SETTINGS))
    with open(out("settings.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    with open(out("environment.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                   "pandas": pd.__version__, "numpy": np.__version__}, f, indent=2)
    names = sorted(f for f in os.listdir(results_dir) if f not in ("files_sha256.txt", "run_output.txt"))
    with open(out("files_sha256.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{b.sha256_file(out(n))}  {n}\n" for n in names)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(main.round(3).to_string(index=False))
    print()
    print(intervals.round(4).to_string(index=False))
    print()
    print(acceptance.to_string(index=False))
    print()
    print(seg[["сегмент", "треков", "исполнителей", "доля хитов", "ROC-AUC C3", "ROC-AUC C1", "precision", "F1",
               "MAE R3", "ПТИ C3", "мало данных"]].round(3).to_string(index=False))
    print()
    print(special.to_string(index=False))
    print()
    print(json.dumps(facts, ensure_ascii=False, indent=1, default=lambda x: round(float(x), 4)))
    print()
    print(signs.round(3).to_string(index=False))
    print("\nХеш настроек:", settings["params_hash"])
    return main


def fit_c3(train):
    """Та же модель C3, что в задании 7 (тот же пайплайн и параметры), — для специальных тестов."""
    from sklearn.linear_model import LogisticRegression
    audio = b.SETTINGS["audio_features"]
    cols = audio + [b.SETTINGS["genre_feature"]]
    return b.audio_genre_pipeline(LogisticRegression(**b.SETTINGS["logistic_regression"]), audio).fit(
        train[cols], train["hit"])


if __name__ == "__main__":
    run()
