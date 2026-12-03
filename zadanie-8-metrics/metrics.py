"""Метрики задания 8.  Определения зафиксированы в metric_spec.md до расчёта на validation.

Главная метрика — попарная точность внутри исполнителя (ПТИ). Она повторяет действие пользователя:
музыкант сравнивает свои треки и выбирает, какой продвигать первым.

Пара считается, если:
  * оба трека у одного основного исполнителя;
  * популярность отличается не меньше чем на MIN_GAP пунктов;
  * это разные песни (нормализованные названия не совпадают).
Пара угадана, если оценка выше у более популярного трека; равные оценки — 0,5 (модель не помогла выбрать).
ПТИ исполнителя — доля угаданных пар; итог — среднее по исполнителям (каждый исполнитель с одним весом).
Исполнители без подходящих пар в среднее не входят, их число сообщается отдельно.
"""
import re

import numpy as np
import pandas as pd

MIN_GAP = 10


def song_key(title):
    """Название без пометок версии: «Song (Remastered)», «Song - Live», «Song [Remix]» -> «song»."""
    full = str(title).lower().strip()
    t = re.split(r"\s+-\s+|\s*\(|\s*\[", full, maxsplit=1)[0].strip()
    return t or full  # «(Intro)»: без этого ключ был бы пустым и все такие треки слились бы в одну песню


def artist_pairs(popularity, score, songs, min_gap=MIN_GAP):
    """Пары одного исполнителя. Возвращает (угадано, всего пар); равные оценки дают 0,5."""
    p = np.asarray(popularity, dtype=float)
    s = np.asarray(score, dtype=float)
    k = np.asarray(songs, dtype=object)
    i, j = np.triu_indices(len(p), 1)
    keep = (np.abs(p[i] - p[j]) >= min_gap) & (k[i] != k[j])
    i, j = i[keep], j[keep]
    if len(i) == 0:
        return 0.0, 0
    hi_first = p[i] > p[j]                                   # кто из пары популярнее
    s_hi = np.where(hi_first, s[i], s[j])
    s_lo = np.where(hi_first, s[j], s[i])
    correct = (s_hi > s_lo).sum() + 0.5 * (s_hi == s_lo).sum()
    return float(correct), int(len(i))


def pairwise_by_artist(df, score, min_gap=MIN_GAP, pair_filter=None):
    """ПТИ по каждому исполнителю.  df: primary_artist, popularity, track_name (+ track_genre для фильтра).
    pair_filter: None — все пары; "same_genre" / "cross_genre" — только пары одного / разных жанров.
    Возвращает DataFrame: исполнитель, пар, угадано, пти."""
    d = df.assign(_score=np.asarray(score, dtype=float), _song=df["track_name"].map(song_key))
    rows = []
    for artist, g in d.groupby("primary_artist", sort=True):
        if len(g) < 2:
            continue
        if pair_filter is None:
            correct, n = artist_pairs(g["popularity"], g["_score"], g["_song"], min_gap)
        else:
            correct, n = 0.0, 0
            genres = g["track_genre"].to_numpy()
            if pair_filter == "same_genre":
                for genre in np.unique(genres):
                    sub = g[genres == genre]
                    c, m = artist_pairs(sub["popularity"], sub["_score"], sub["_song"], min_gap)
                    correct, n = correct + c, n + m
            elif pair_filter == "cross_genre":
                c_all, n_all = artist_pairs(g["popularity"], g["_score"], g["_song"], min_gap)
                c_same, n_same = 0.0, 0
                for genre in np.unique(genres):
                    sub = g[genres == genre]
                    c, m = artist_pairs(sub["popularity"], sub["_score"], sub["_song"], min_gap)
                    c_same, n_same = c_same + c, n_same + m
                correct, n = c_all - c_same, n_all - n_same
            else:
                raise ValueError(f"неизвестный фильтр пар: {pair_filter}")
        if n:
            rows.append((artist, n, correct, correct / n))
    return pd.DataFrame(rows, columns=["исполнитель", "пар", "угадано", "пти"])


def pairwise_accuracy(df, score, min_gap=MIN_GAP, pair_filter=None):
    """Итог ПТИ: среднее по исполнителям (главная метрика) и доля угаданных среди всех пар (справочно)."""
    return summarize(pairwise_by_artist(df, score, min_gap, pair_filter))


def summarize(per):
    """Итог по таблице pairwise_by_artist."""
    if per.empty:
        return {"ПТИ": np.nan, "ПТИ по парам": np.nan, "исполнителей": 0, "пар": 0}
    return {"ПТИ": float(per["пти"].mean()), "ПТИ по парам": float(per["угадано"].sum() / per["пар"].sum()),
            "исполнителей": int(len(per)), "пар": int(per["пар"].sum())}


def best_first(df, score, min_gap=MIN_GAP):
    """Диагностика (добавлена после ревью, в приёмке не участвует): поставлен ли первым лучший трек.
    Для каждого исполнителя, у которого есть трек хотя бы на min_gap хуже лучшего: «угадано», если трек с наибольшей
    оценкой входит в лучшие (popularity не ниже максимума минус min_gap − 1). При равных оценках — доля лучших
    среди треков с наибольшей оценкой. Возвращает (доля угаданных, ожидание при случайном выборе, исполнителей)."""
    d = df.assign(_s=np.asarray(score, dtype=float))
    hits, rand = [], []
    for _, g in d.groupby("primary_artist", sort=True):
        p, s = g["popularity"].to_numpy(dtype=float), g["_s"].to_numpy()
        if len(g) < 2 or p.max() - p.min() < min_gap:
            continue
        good = p >= p.max() - (min_gap - 1)
        top = s == s.max()
        hits.append(good[top].mean())
        rand.append(good.mean())
    if not hits:
        return np.nan, np.nan, 0
    return float(np.mean(hits)), float(np.mean(rand)), len(hits)


def bootstrap_mean_by_artist(per_a, per_b=None, resamples=500, seed=42):
    """95-% интервал ПТИ (или разницы ПТИ двух моделей) бутстрепом по исполнителям.
    per_a, per_b — результаты pairwise_by_artist на одних и тех же исполнителях."""
    a = per_a.set_index("исполнитель")["пти"]
    v = a.to_numpy() if per_b is None else (a - per_b.set_index("исполнитель")["пти"].reindex(a.index)).to_numpy()
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(resamples)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
