"""Задание 10: замер ресурсов для альтернатив, которые уже запускались (C1, C3, C3 + аудио × жанр).

Запуск из папки задания:  python measure.py
Качество здесь не пересчитывается: оно берётся из результатов заданий 8 и 9 (ссылки в architecture_matrix.md).
Замеряется только то, чего там нет: время обучения, задержка ответа на один запрос и размер сохранённой модели.
Запрос = все треки одного исполнителя из validation (так сервис будет использоваться: музыкант присылает свои треки).
Время зависит от компьютера, поэтому результат не проверяется на побайтное совпадение, а пишется вместе с описанием машины.
"""
import json
import os
import pickle
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in ("zadanie-6-annotation", "zadanie-7-baseline", "zadanie-8-metrics", "zadanie-9-experiment"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))

import baseline as b  # noqa: E402
import experiment as e9  # noqa: E402

RESULTS = os.path.join(HERE, "results")
FIT_REPEATS = 3
QUERY_REPEATS = 20


class GenreRate:
    """C1 из задания 7 в виде модели с fit/predict: доля хитов жанра в train, неизвестный жанр — общая доля."""

    def fit(self, train):
        self.rates_ = train.groupby(b.SETTINGS["genre_feature"])["hit"].mean().to_dict()
        self.fallback_ = float(train["hit"].mean())
        return self

    def score(self, df):
        return df[b.SETTINGS["genre_feature"]].map(self.rates_).fillna(self.fallback_).to_numpy()


def variants():
    return {
        "C1 доля хитов в жанре": (lambda: GenreRate(), lambda m, tr: m.fit(tr), lambda m, df: m.score(df)),
        "C3 логистическая регрессия": (e9.baseline_pipeline, lambda m, tr: e9.fit(m, tr)[0], e9.scores_of),
        "C3 + аудио × жанр": (e9.candidate_pipeline, lambda m, tr: e9.fit(m, tr)[0], e9.scores_of),
    }


def run(results_dir=RESULTS):
    os.makedirs(results_dir, exist_ok=True)
    train, valid = b.load_data()
    groups = [g for _, g in valid.groupby("primary_artist", sort=True) if len(g) >= 2]
    sizes = np.array([len(g) for g in groups])
    rows = []
    for name, (make, fit, score) in variants().items():
        fit_times, model = [], None
        for _ in range(FIT_REPEATS):
            t0 = time.perf_counter()
            model = fit(make(), train)
            fit_times.append(time.perf_counter() - t0)
        score(model, groups[0])  # прогрев
        per_query = []
        for g in groups:
            t0 = time.perf_counter()
            for _ in range(QUERY_REPEATS):
                score(model, g)
            per_query.append((time.perf_counter() - t0) / QUERY_REPEATS * 1000)
        per_query = np.array(per_query)
        rows.append({
            "вариант": name,
            "обучение, с (медиана из 3)": round(float(np.median(fit_times)), 2),
            "ответ на запрос, мс (медиана)": round(float(np.median(per_query)), 2),
            "ответ на запрос, мс (95-й перцентиль)": round(float(np.percentile(per_query, 95)), 2),
            "размер модели, КБ (pickle)": round(len(pickle.dumps(model)) / 1024, 1),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(results_dir, "resources.csv"), index=False, lineterminator="\n")
    info = {
        "запросов (исполнители validation с ≥ 2 треками)": len(groups),
        "треков в запросе: медиана": float(np.median(sizes)), "треков в запросе: максимум": int(sizes.max()),
        "повторов на запрос": QUERY_REPEATS, "повторов обучения": FIT_REPEATS,
        "строк train": len(train),
        "компьютер": {"процессор": platform.processor(), "система": platform.platform(), "ядер": os.cpu_count()},
        "версии": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                   "numpy": np.__version__},
    }
    with open(os.path.join(results_dir, "resources_info.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return table


if __name__ == "__main__":
    run()
