"""Веб-демонстрация прогноза популярности трека.

Запуск из корня репозитория:  streamlit run zadanie-1-plan/app.py
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import popularity

st.set_page_config(page_title="Прогноз популярности трека", page_icon="🎵")


@st.cache_resource
def get_model():
    return popularity.load()


model, meta = get_model()
full = meta["results"][-1]
base = meta["results"][0]

st.title("Прогноз популярности трека")
st.write("Введите аудиохарактеристики трека — модель оценит его популярность на Spotify "
         "по шкале от 0 до 100. Обязательны танцевальность и энергичность, остальное можно не трогать: "
         "тогда берётся типичное (медианное) значение по обучающим данным.")

col1, col2 = st.columns(2)
with col1:
    danceability = st.slider("Танцевальность (danceability)", 0.0, 1.0, 0.70, 0.01)
with col2:
    energy = st.slider("Энергичность (energy)", 0.0, 1.0, 0.80, 0.01)

genres = meta["genres"]
genre = st.selectbox("Жанр (track_genre)", genres, index=genres.index("pop"))

values = {"danceability": danceability, "energy": energy, "track_genre": genre}

# (признак, подпись, мин, макс, шаг, множитель для показа). Слайдер стоит на медиане;
# пока его не сдвинули, в модель идёт точная медиана, а не округлённое значение слайдера.
OPTIONAL = [
    ("valence", "Позитивность (valence)", 0.0, 1.0, 0.01, 1),
    ("acousticness", "Акустичность (acousticness)", 0.0, 1.0, 0.01, 1),
    ("speechiness", "Доля речи (speechiness)", 0.0, 1.0, 0.01, 1),
    ("instrumentalness", "Инструментальность (instrumentalness)", 0.0, 1.0, 0.01, 1),
    ("liveness", "Живое исполнение (liveness)", 0.0, 1.0, 0.01, 1),
    ("loudness", "Громкость, дБ (loudness)", -40.0, 0.0, 0.5, 1),
    ("tempo", "Темп, BPM (tempo)", 40.0, 220.0, 1.0, 1),
    ("duration_ms", "Длительность, мин", 0.5, 10.0, 0.1, 1 / 60000),
]

with st.expander("Остальные характеристики (необязательно)"):
    d = meta["defaults"]
    for name, label, lo, hi, step, k in OPTIONAL:
        start = float(round(d[name] * k / step) * step)
        v = st.slider(label, lo, hi, start, step, key=name)
        if abs(v - start) > 1e-9:
            values[name] = v / k
    values["explicit"] = int(st.checkbox("Ненормативная лексика (explicit)", value=False))

try:
    score = popularity.predict(model, meta, values)
except ValueError as e:
    st.error(f"Ошибка ввода: {e}")
    st.stop()

st.metric("Прогноз популярности", f"{score:.0f} из 100")
st.progress(score / 100)

st.caption(
    f"Средняя ошибка модели на тестовых треках (MAE) — {full['mae']:.1f} пункта, "
    f"у простого прогноза «всем медиану» — {base['mae']:.1f}. "
    f"Тест — {meta['rows']['test']} треков исполнителей, которых модель не видела при обучении. "
    "Популярность сильно зависит от известности артиста и продвижения, а этого в данных нет, "
    "поэтому прогноз приблизительный.")
