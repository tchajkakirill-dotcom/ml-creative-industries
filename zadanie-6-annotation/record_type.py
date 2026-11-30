"""Автоматическое правило «тип записи» для всего набора и для проверки ручной разметки.

Правило не обучается на данных: это фиксированный набор признаков из инструкции разметчика.
Номер версии правила совпадает с номером версии инструкции. Старые версии сохранены, чтобы
результаты пилота и контроля можно было повторить.
"""
import re

# ---------------- Версия 1.0 (до пилота) ----------------
# Пометки производной версии (ищутся только в «пометке» названия: после « - » или в скобках)
VERSION_MARKERS_V1_0 = [
    r"remix", r"\bmix\b", r"\blive\b", r"en vivo", r"ao vivo", r"en directo", r"acoustic", r"ac[uú]stico",
    r"unplugged", r"instrumental", r"sped up", r"slowed", r"karaoke", r"\bcover\b", r"version", r"versi[oó]n",
]
# Пометки, которые НЕ делают запись версией (та же запись)
SAME_RECORDING_V1_0 = [r"remaster", r"radio edit"]
# Слова, указывающие на шум или звуки природы
NOISE_WORDS_V1_0 = [r"white noise", r"brown noise", r"pink noise", r"rain sounds?", r"ocean waves", r"thunder",
                    r"nature sounds", r"\basmr\b"]
SPEECH_GENRES_V1_0 = {"comedy"}
SPEECH_THRESHOLD = 0.66  # по описанию набора: выше 0,66 — запись, вероятно, состоит только из речи


def title_tags(track_name: str) -> str:
    """Пометки названия: текст после « - » и внутри круглых/квадратных скобок."""
    name = str(track_name)
    tags = re.findall(r"[\(\[]([^\)\]]*)[\)\]]", name)
    if " - " in name:
        tags.append(name.split(" - ", 1)[1])
    return " | ".join(tags).lower()


def _any(patterns, text):
    return any(re.search(p, text) for p in patterns)


def record_type_v1_0(track_name, track_genre, speechiness):
    name = str(track_name).lower()
    if track_genre in SPEECH_GENRES_V1_0 or speechiness > SPEECH_THRESHOLD or _any(NOISE_WORDS_V1_0, name):
        return "не музыка"
    tags = title_tags(track_name)
    if _any(SAME_RECORDING_V1_0, tags) and not _any([r"remix", r"\blive\b"], tags):
        return "песня"
    if _any(VERSION_MARKERS_V1_0, tags):
        return "версия"
    return "песня"


# ---------------- Версия 1.1 (после журнала расхождений пилота) ----------------
# Пометки той же записи: вырезаются из пометок до поиска признаков версии
SAME_RECORDING_V1_1 = [r"\d{0,4} ?remaster(ed)?( \d{4})?", r"remasterizad[oa]( \d{4})?", r"radio (edit|mix)",
                       r"(extended|full|single|album|original|short) (version|mix|edit)", r"\bmono\b", r"\bstereo\b"]
VERSION_MARKERS_V1_1 = [
    r"remix", r"\bmix\b", r"bootleg", r"\bre-?edit\b", r"rework", r"\bflip\b", r"\bvip\b", r"mash-?up",
    r"\blive\b", r"en vivo", r"ao vivo", r"en directo", r"acoustic", r"ac[uú]stic[oa]", r"unplugged", r"stripped",
    r"instrumental", r"orchestra", r"piano version", r"sped up", r"slowed", r"nightcore", r"karaoke", r"\bcover\b",
]
# Пометки концертного альбома или альбома каверов
ALBUM_VERSION_MARKERS_V1_1 = [r"\bao vivo\b", r"\ben vivo\b", r"en directo", r"\(live\b", r"\blive (at|in|from)\b",
                              r"unplugged", r"tribute", r"\bcovers\b", r"karaoke", r"lullaby renditions",
                              r"in the style of"]
# Признаки шума ищутся в названии трека, альбома и в имени исполнителя
NOISE_WORDS_V1_1 = [r"(white|brown|pink|gr[ae]y) noise", r"rain sounds?", r"sounds? of (the )?rain",
                    r"rain (storm )?sound", r"ocean waves", r"nature (sounds|recordings)", r"sleep sounds",
                    r"thunderstorm sounds?", r"\basmr\b", r"rauschen"]
COMEDY_SPEECH_THRESHOLD = 0.40  # в жанре comedy стендап имеет speechiness 0,45–0,66, юмористические песни — ниже


def _drop_source(text):
    """Убрать указание на источник: «from the film White Noise» не означает шум."""
    return re.sub(r"from (the )?(film|movie|series|motion picture)?[^|\)\]]*", " ", text)


def record_type_v1_1(track_name, album_name, artists, track_genre, speechiness):
    meta = _drop_source(" | ".join(str(x).lower() for x in (track_name, album_name, artists)))
    if speechiness > SPEECH_THRESHOLD or _any(NOISE_WORDS_V1_1, meta):
        return "не музыка"
    if track_genre == "comedy" and speechiness > COMEDY_SPEECH_THRESHOLD:
        return "не музыка"
    tags = title_tags(track_name)
    for p in SAME_RECORDING_V1_1:
        tags = re.sub(p, " ", tags)
    if _any(VERSION_MARKERS_V1_1, tags) or _any(ALBUM_VERSION_MARKERS_V1_1, str(album_name).lower()):
        return "версия"
    return "песня"


# ---------------- Версия 1.2 (после контроля 1 и аудита исключений) ----------------
# Слова шума — только целыми словами («Sound Signature Sounds» не содержит «nature sounds»)
NOISE_WORDS_V1_2 = [r"\b(white|brown|pink|gr[ae]y) noise\b", r"\brain sounds?\b", r"\bsounds? of (the )?rain\b",
                    r"\brain (storm )?sounds?\b", r"\bocean waves\b", r"\bnature (sounds|recordings)\b",
                    r"\bsleep sounds\b", r"\bthunderstorm sounds?\b", r"\basmr\b", r"rauschen\b"]
# Жанры фоновых записей: только здесь слова шума в названии трека или альбома означают шум.
# В остальных жанрах шумом считается только исполнитель с таким именем (Rain Sounds, Nature Sounds).
BACKGROUND_GENRES_V1_2 = {"sleep", "study", "ambient", "new-age", "chill", "children", "kids"}
# Жанры, где speechiness > 0,66 означает речь (стендап, сказки); в остальных это только подсказка
SPEECH_GENRES_V1_2 = {"comedy", "children", "kids", "sleep", "study"}
ALBUM_REMIX_V1_2 = r"\bremix(es)?\b"
# «Queen For Babies», «Beatles For Babies» — альбомы-трибьюты (имя исполнителя + For Babies);
# сборники «Nursery Rhymes for Babies», «Lullabies for Babies» сюда не попадают
TRIBUTE_FOR_BABIES_V1_2 = r"^[^:,]{1,30} for babies$"
NOT_TRIBUTE_WORDS_V1_2 = r"rhymes|lullab|songs|music|sleep|nursery|baby|bedtime|classics"


def _album_version_v1_2(track_name, album_name):
    album = str(album_name).lower()
    if _any(ALBUM_VERSION_MARKERS_V1_1, album):
        return True
    if re.search(TRIBUTE_FOR_BABIES_V1_2, album) and not re.search(NOT_TRIBUTE_WORDS_V1_2, album):
        return True
    # ремикс в названии альбома не применяется к треку, помеченному как оригинал (Original Mix в сборнике ремиксов)
    if re.search(ALBUM_REMIX_V1_2, album) and not re.search(r"\boriginal\b", title_tags(track_name)):
        return True
    return False
VERSION_MARKERS_V1_2 = VERSION_MARKERS_V1_1 + [r"カバー"]  # セルフカバー — self cover


def _drop_source_v1_2(text):
    """Убрать указание на источник: «from the film White Noise» не означает шум."""
    return re.sub(r"\bfrom (the )?(film|movie|series|motion picture|tv|\")[^|\)\]]*", " ", text)


def record_type_v1_2(track_name, album_name, artists, track_genre, speechiness):
    title_album = _drop_source_v1_2(" | ".join(str(x).lower() for x in (track_name, album_name)))
    noise = _any(NOISE_WORDS_V1_2, str(artists).lower()) or (
        track_genre in BACKGROUND_GENRES_V1_2 and _any(NOISE_WORDS_V1_2, title_album))
    if noise:
        return "не музыка"
    if track_genre in SPEECH_GENRES_V1_2 and speechiness > SPEECH_THRESHOLD:
        return "не музыка"
    if track_genre == "comedy" and speechiness > COMEDY_SPEECH_THRESHOLD:
        return "не музыка"
    tags = title_tags(track_name)
    for p in SAME_RECORDING_V1_1:
        tags = re.sub(p, " ", tags)
    if _any(VERSION_MARKERS_V1_2, tags):
        return "версия"
    if _album_version_v1_2(track_name, album_name):
        return "версия"
    return "песня"


def record_type_v1_2_draw(track_name, album_name, artists, track_genre, speechiness):
    """Правило 1.2 в том виде, в каком им отбирались карточки контроля 2 (нужно только для повтора отбора).

    Отличалось от итогового 1.2 двумя ошибками, найденными при повторной проверке: «… for babies» ловило
    детские сборники без запятой в названии, а пометка Original у трека отключала все пометки альбома,
    а не только ремикс. В полном наборе это меняет класс одной записи.
    """
    label = record_type_v1_2(track_name, album_name, artists, track_genre, speechiness)
    if label == "не музыка" or _any(VERSION_MARKERS_V1_2, title_tags(track_name)):
        return label
    album = str(album_name).lower()
    markers = ALBUM_VERSION_MARKERS_V1_1 + [ALBUM_REMIX_V1_2, TRIBUTE_FOR_BABIES_V1_2]
    original = re.search(r"\boriginal\b", title_tags(track_name))
    return "версия" if not original and _any(markers, album) else "песня"


def record_type(row, version):
    """row — словарь или строка DataFrame с полями track_name, album_name, artists, track_genre, speechiness."""
    if version == "1.0":
        return record_type_v1_0(row["track_name"], row["track_genre"], float(row["speechiness"]))
    if version == "1.1":
        return record_type_v1_1(row["track_name"], row["album_name"], row["artists"], row["track_genre"],
                                float(row["speechiness"]))
    if version == "1.2":
        return record_type_v1_2(row["track_name"], row["album_name"], row["artists"], row["track_genre"],
                                float(row["speechiness"]))
    if version == "1.2-draw":
        return record_type_v1_2_draw(row["track_name"], row["album_name"], row["artists"], row["track_genre"],
                                     float(row["speechiness"]))
    raise ValueError(f"неизвестная версия правила: {version}")
