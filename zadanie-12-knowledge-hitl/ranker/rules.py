"""Правила, которые модуль берёт из прошлых заданий.

record_type — правило «тип записи» версии 1.2 из zadanie-6-annotation/record_type.py (там же журнал, почему
оно такое). song_key — ключ песни из zadanie-8-metrics/metrics.py.

Код скопирован, а не импортирован, чтобы модуль можно было запустить из своей папки без соседних заданий.
Чтобы копия не разошлась с оригиналом, тест test_rules_match_originals (tests/test_hitl.py) прогоняет обе
версии по всему исходному набору (114 000 строк) и сравнивает ответы. Ему нужны данные задания 6 и pandas.
"""
import re

SPEECH_THRESHOLD = 0.66
COMEDY_SPEECH_THRESHOLD = 0.40

SAME_RECORDING = [r"\d{0,4} ?remaster(ed)?( \d{4})?", r"remasterizad[oa]( \d{4})?", r"radio (edit|mix)",
                  r"(extended|full|single|album|original|short) (version|mix|edit)", r"\bmono\b", r"\bstereo\b"]
VERSION_MARKERS = [
    r"remix", r"\bmix\b", r"bootleg", r"\bre-?edit\b", r"rework", r"\bflip\b", r"\bvip\b", r"mash-?up",
    r"\blive\b", r"en vivo", r"ao vivo", r"en directo", r"acoustic", r"ac[uú]stic[oa]", r"unplugged", r"stripped",
    r"instrumental", r"orchestra", r"piano version", r"sped up", r"slowed", r"nightcore", r"karaoke", r"\bcover\b",
    r"カバー",
]
ALBUM_VERSION_MARKERS = [r"\bao vivo\b", r"\ben vivo\b", r"en directo", r"\(live\b", r"\blive (at|in|from)\b",
                         r"unplugged", r"tribute", r"\bcovers\b", r"karaoke", r"lullaby renditions",
                         r"in the style of"]
NOISE_WORDS = [r"\b(white|brown|pink|gr[ae]y) noise\b", r"\brain sounds?\b", r"\bsounds? of (the )?rain\b",
               r"\brain (storm )?sounds?\b", r"\bocean waves\b", r"\bnature (sounds|recordings)\b",
               r"\bsleep sounds\b", r"\bthunderstorm sounds?\b", r"\basmr\b", r"rauschen\b"]
BACKGROUND_GENRES = {"sleep", "study", "ambient", "new-age", "chill", "children", "kids"}
SPEECH_GENRES = {"comedy", "children", "kids", "sleep", "study"}
ALBUM_REMIX = r"\bremix(es)?\b"
TRIBUTE_FOR_BABIES = r"^[^:,]{1,30} for babies$"
NOT_TRIBUTE_WORDS = r"rhymes|lullab|songs|music|sleep|nursery|baby|bedtime|classics"


def title_tags(track_name):
    """Пометки названия: текст после « - » и внутри круглых/квадратных скобок."""
    name = str(track_name)
    tags = re.findall(r"[\(\[]([^\)\]]*)[\)\]]", name)
    if " - " in name:
        tags.append(name.split(" - ", 1)[1])
    return " | ".join(tags).lower()


def _any(patterns, text):
    return any(re.search(p, text) for p in patterns)


def _drop_source(text):
    """«from the film White Noise» не означает шум."""
    return re.sub(r"\bfrom (the )?(film|movie|series|motion picture|tv|\")[^|\)\]]*", " ", text)


def _album_version(track_name, album_name):
    album = str(album_name).lower()
    if _any(ALBUM_VERSION_MARKERS, album):
        return True
    if re.search(TRIBUTE_FOR_BABIES, album) and not re.search(NOT_TRIBUTE_WORDS, album):
        return True
    if re.search(ALBUM_REMIX, album) and not re.search(r"\boriginal\b", title_tags(track_name)):
        return True
    return False


def record_type(track_name, album_name, artists, track_genre, speechiness):
    """«песня», «версия» или «не музыка» (правило 1.2)."""
    title_album = _drop_source(" | ".join(str(x).lower() for x in (track_name, album_name)))
    noise = _any(NOISE_WORDS, str(artists).lower()) or (
        track_genre in BACKGROUND_GENRES and _any(NOISE_WORDS, title_album))
    if noise:
        return "не музыка"
    if track_genre in SPEECH_GENRES and speechiness > SPEECH_THRESHOLD:
        return "не музыка"
    if track_genre == "comedy" and speechiness > COMEDY_SPEECH_THRESHOLD:
        return "не музыка"
    tags = title_tags(track_name)
    for p in SAME_RECORDING:
        tags = re.sub(p, " ", tags)
    if _any(VERSION_MARKERS, tags):
        return "версия"
    if _album_version(track_name, album_name):
        return "версия"
    return "песня"


def song_key(title):
    """Название без пометок версии: «Song (Remastered)», «Song - Live», «Song [Remix]» -> «song»."""
    full = str(title).lower().strip()
    t = re.split(r"\s+-\s+|\s*\(|\s*\[", full, maxsplit=1)[0].strip()
    return t or full
