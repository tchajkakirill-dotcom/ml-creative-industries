"""Ядро модуля: запрос (словарь) -> проверка -> фильтр «не музыка» -> жанр -> модель C3 -> порядок -> ответ.

Здесь нет ни HTTP, ни чтения файлов запросов: функция Ranker.rank принимает уже разобранный JSON и
возвращает (код HTTP, тело ответа). Поэтому одно и то же ядро работает и в server.py, и в cli.py, и в тестах.
Нужна только стандартная библиотека Python.
"""
import hashlib
import json
import math
import os
import re
import threading
import uuid
from datetime import datetime, timezone

from .rules import record_type, song_key

MODULE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(MODULE_DIR, "config.json")

TEXT_FIELDS = ["track_name", "artists", "album_name", "track_genre"]
OPTIONAL_TEXT = {"album_name"}
FEATURES_SOURCES = {
    "in_dataset": "трек есть в наборе Spotify Tracks",
    "spotify_table": "признаки взяты из другой таблицы с признаками Spotify",
    "other_tool": "признаки посчитаны другой программой",
    "unknown": "не знаю, откуда признаки",
}
TRUE_WORDS = {"true", "1", "да", "yes"}
FALSE_WORDS = {"false", "0", "нет", "no"}
FALLBACK_HASHED = ["overall", "genres", "features", "feature_ranges"]
NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")

NOTICE_PILOT = ("Экспериментально. В проверке модель в среднем угадывала порядок в 53,6 % пар треков одного "
                "исполнителя и одного жанра (пары с разницей популярности от 10 пунктов), случайный выбор дал бы "
                "50 %. Из треков с меткой «потенциальный хит» хитами оказалась примерно половина (precision 0,518). "
                "score — это оценка модели от 0 до 1 для сравнения треков внутри жанра, а не вероятность успеха. "
                "Известность исполнителя, продвижение и плейлисты модель не учитывает.")
NOTICE_NORMAL = ("Модель не прошла пороги задания 8, поэтому в обычном режиме оценки и порядок скрыты. "
                 "Показаны проверка данных и доля хитов жанра по обучающей выборке.")
NOTICE_FALLBACK = ("Модель недоступна, порядок не рассчитан. Показана только доля хитов жанра по обучающей "
                   "выборке (у всех треков одного жанра она одинаковая, поэтому это не прогноз).")


class RequestError(Exception):
    """Ошибка всего запроса (HTTP 400/413): дальше строк не идём."""

    def __init__(self, code, message, http_status=400):
        super().__init__(message)
        self.code, self.message, self.http_status = code, message, http_status


def canonical_sha256(obj):
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    need = ["config_version", "host", "port", "mode", "max_tracks", "max_body_bytes", "max_text_chars",
            "model_file", "fallback_file", "expected_model_version", "log_file", "feedback_file"]
    missing = [k for k in need if k not in cfg]
    if missing:
        raise ValueError(f"в {path} нет параметров: {', '.join(missing)}")
    if cfg["mode"] not in ("pilot", "normal"):
        raise ValueError("mode в конфигурации должен быть pilot или normal")
    for k in ("max_tracks", "max_body_bytes", "max_text_chars", "port"):
        if not isinstance(cfg[k], int) or isinstance(cfg[k], bool) or cfg[k] <= 0:
            raise ValueError(f"{k} в конфигурации должен быть целым положительным числом")
    return cfg


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(MODULE_DIR, path)


def short(value, limit=40):
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "…"


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


# ---------------- загрузка модели и резерва ----------------
def load_model(path, expected_version):
    """Возвращает (модель, None) или (None, причина). Исключения наружу не выпускает."""
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        w = m["weights"]
        if canonical_sha256(w) != m["weights_sha256"]:
            return None, "контрольная сумма весов не совпала с записанной в model.json"
        if m.get("model_version") != expected_version:
            return None, f"версия модели {m.get('model_version')} не та, что в конфигурации ({expected_version})"
        n = len(w["features"])
        if not (len(w["mean"]) == len(w["scale"]) == len(w["coef"]) == n) or min(w["scale"]) <= 0:
            return None, "в model.json несогласованные размеры весов"
        if set(m["feature_ranges"]) != set(w["features"]) - {"explicit"}:
            return None, "в model.json диапазоны не для тех признаков"
        float(m["threshold"])
        return m, None
    except FileNotFoundError:
        return None, "файл модели не найден"
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"model.json не читается: {type(e).__name__}"


def load_fallback(path):
    try:
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        if canonical_sha256({k: r[k] for k in FALLBACK_HASHED}) != r["sha256"]:
            return None, "контрольная сумма genre_rates.json не совпала"
        if set(r["feature_ranges"]) != set(r["features"]) - {"explicit"}:
            return None, "в genre_rates.json диапазоны не для тех признаков"
        return r, None
    except FileNotFoundError:
        return None, "файл genre_rates.json не найден"
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"genre_rates.json не читается: {type(e).__name__}"


# ---------------- проверка одной строки ----------------
def parse_number(value):
    """Число или строка с числом (десятичная точка или запятая). Логические значения не числа."""
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, (int, float)):
            x = float(value)  # целое из сотен цифр даёт OverflowError
        elif isinstance(value, str):
            s = value.strip().replace(",", ".")
            if not NUMBER_RE.match(s):
                return None
            x = float(s)
        else:
            return None
    except (OverflowError, ValueError):
        return None
    return x if math.isfinite(x) else None


def num(x):
    """Число для сообщения: целое без «.0», дробное как есть (без округления, чтобы граница была видна)."""
    return str(int(x)) if x == int(x) and abs(x) < 1e15 else repr(x)


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in TRUE_WORDS:
            return True
        if s in FALSE_WORDS:
            return False
    return None


def check_row(raw, features, ranges, max_chars):
    """Возвращает (нормализованная строка, список ошибок полей)."""
    if not isinstance(raw, dict):
        return None, [{"field": None, "code": "row_must_be_object",
                       "message": f"строка должна быть объектом с полями трека, получено {type(raw).__name__}"}]
    row, errors = {}, []
    for f in TEXT_FIELDS:
        v = raw.get(f)
        if v is None:
            if f in OPTIONAL_TEXT:
                row[f] = ""
                continue
            errors.append({"field": f, "code": "missing_field", "message": f"нет поля {f}"})
            continue
        if not isinstance(v, str):
            errors.append({"field": f, "code": "must_be_string", "message": f"{f}: нужна строка, получено {short(v)}"})
            continue
        v = v.strip()
        if not v and f not in OPTIONAL_TEXT:
            errors.append({"field": f, "code": "empty_text", "message": f"{f}: пустая строка"})
        elif len(v) > max_chars:
            errors.append({"field": f, "code": "text_too_long",
                           "message": f"{f}: {len(v)} символов, можно не больше {max_chars}"})
        else:
            row[f] = v
    if "track_genre" in row:
        row["track_genre"] = row["track_genre"].lower()

    for f in features:
        if f not in raw or raw[f] is None or raw[f] == "":
            errors.append({"field": f, "code": "missing_field", "message": f"нет значения {f}"})
            continue
        if f == "explicit":
            b = parse_bool(raw[f])
            if b is None:
                errors.append({"field": f, "code": "must_be_bool",
                               "message": f"explicit: нужно true/false (или 1/0, да/нет), получено {short(raw[f])}"})
            else:
                row[f] = b
            continue
        x = parse_number(raw[f])
        if x is None:
            errors.append({"field": f, "code": "must_be_number", "message": f"{f}: нужно число, получено {short(raw[f])}"})
            continue
        r = ranges[f]
        if r["integer"] and x != int(x):
            errors.append({"field": f, "code": "must_be_integer", "message": f"{f}: нужно целое число, получено {num(x)}"})
            continue
        if not r["min"] <= x <= r["max"]:
            errors.append({"field": f, "code": "out_of_range",
                           "message": f"{f} = {num(x)} вне диапазона train [{num(r['min'])}; {num(r['max'])}], "
                                      f"такие значения модель не видела"})
            continue
        row[f] = x
    return (row if not errors else None), errors


# ---------------- модуль ----------------
class Ranker:
    def __init__(self, config):
        self.config = config
        self.model, self.model_error = load_model(resolve(config["model_file"]), config["expected_model_version"])
        self.fallback, self.fallback_error = load_fallback(resolve(config["fallback_file"]))
        # список признаков и диапазоны нужны для проверки ввода и в резервном режиме,
        # поэтому при сломанной модели берутся из копии в genre_rates.json
        source = self.model or self.fallback
        self.features = source["weights"]["features"] if self.model else (source["features"] if source else [])
        self.ranges = source["feature_ranges"] if source else {}

    def health(self):
        if self.model:
            state = "ready"
        elif self.fallback and self.features:
            state = "fallback"
        else:
            state = "error"
        return {"status": state, "mode": self.config["mode"], "config_version": self.config["config_version"],
                "model": self.model_info(), "model_error": self.model_error, "fallback_error": self.fallback_error}

    def model_info(self, fallback_reason=None):
        if self.model and not fallback_reason:
            m = self.model
            return {"name": m["name"], "description": m["description"], "model_version": m["model_version"],
                    "data_version": m["data_version"], "weights_sha256": m["weights_sha256"]}
        if self.fallback:
            return {"name": self.fallback["name"], "description": self.fallback["description"],
                    "data_version": self.fallback["data_version"], "reason": fallback_reason or self.model_error}
        return None

    def score(self, row):
        w = self.model["weights"]
        z = w["intercept"]
        for f, mean, scale, coef in zip(w["features"], w["mean"], w["scale"], w["coef"]):
            z += coef * (float(row[f]) - mean) / scale
        g = w["genres"].get(row["track_genre"])
        if g is not None:
            z += g
        return sigmoid(z)

    def genre_rate(self, genre):
        if not self.fallback:
            return None, None
        known = genre in self.fallback["genres"]
        return (self.fallback["genres"][genre] if known else self.fallback["overall"]), known

    # ---------- главный метод ----------
    def rank(self, payload, request_id=None):
        """payload — разобранный JSON. Возвращает (http_status, body)."""
        cfg = self.config
        try:
            tracks, source = self._check_request(payload)
        except RequestError as e:
            return e.http_status, {"status": "invalid_request", "error": e.code, "message": e.message}
        if not self.features or (self.model is None and self.fallback is None):
            return 503, {"status": "error", "error": "service_unavailable",
                         "message": "сервис не готов к работе: не читаются ни модель, ни резервные данные",
                         "model_error": self.model_error, "fallback_error": self.fallback_error}

        accepted, rejected, seen = [], [], {}
        for i, raw in enumerate(tracks, start=1):
            row, errors = check_row(raw, self.features, self.ranges, cfg["max_text_chars"])
            if errors:
                rejected.append({"row_id": i, "reason": "invalid_fields", "errors": errors})
                continue
            key = json.dumps(row, sort_keys=True, ensure_ascii=False)
            if key in seen:
                rejected.append({"row_id": i, "reason": "duplicate_row", "same_as": seen[key],
                                 "message": f"строка полностью совпадает со строкой {seen[key]}, считается одним треком"})
                continue
            seen[key] = i
            kind = record_type(row["track_name"], row["album_name"], row["artists"], row["track_genre"],
                               row["speechiness"])
            if kind == "не музыка":
                rejected.append({"row_id": i, "reason": "not_music",
                                 "message": "похоже на запись без музыки (речь, шум, звуки природы) по правилу 1.2, "
                                            "такие записи не оцениваю"})
                continue
            row["row_id"], row["record_type"] = i, kind
            accepted.append(row)

        fallback_reason = None
        scores = {}
        if accepted and self.model:
            try:
                scores = {r["row_id"]: self.score(r) for r in accepted}
            except Exception as e:  # любой сбой расчёта уводит в резервный путь
                fallback_reason = f"ошибка при расчёте оценки: {type(e).__name__}"
                scores = {}
        use_model = bool(accepted) and self.model is not None and fallback_reason is None
        if accepted and not use_model and self.fallback is None:
            return 503, {"status": "error", "error": "service_unavailable",
                         "message": "модель не сработала, а резервные данные не читаются"}

        results = self._results(accepted, scores, use_model)
        if not accepted:
            status = "rejected"
        elif not use_model:
            status = "fallback"
        elif rejected:
            status = "partial"
        else:
            status = "ok"

        warnings = []
        if source in ("other_tool", "unknown"):
            warnings.append({"code": "features_scale_unknown",
                             "message": "признаки могут быть не в шкалах Spotify, тогда оценки неверны: модель "
                                        "училась только на признаках из Spotify"})
        if use_model and any(not r["genre_known"] for r in results):
            warnings.append({"code": "unknown_genre",
                             "message": "есть жанры, которых не было в обучающей выборке: для них жанровая часть "
                                        "оценки нулевая и метки «потенциальный хит» нет"})

        if status == "rejected":
            notice = "Ни одна строка не прошла проверку, причины в списке rejected."
        elif not use_model:
            notice = NOTICE_FALLBACK
        else:
            notice = NOTICE_PILOT if cfg["mode"] == "pilot" else NOTICE_NORMAL
        body = {
            "request_id": request_id or uuid.uuid4().hex[:12],
            "status": status,
            "mode": cfg["mode"],
            "config_version": cfg["config_version"],
            "model": self.model_info(None if use_model or not accepted else (fallback_reason or self.model_error)),
            "counts": {"received": len(tracks), "accepted": len(accepted), "rejected": len(rejected)},
            "results": results,
            "rejected": rejected,
            "warnings": warnings,
            "notice": notice,
            "human_decision_required": True,
        }
        return 200, body

    def _check_request(self, payload):
        cfg = self.config
        if not isinstance(payload, dict):
            raise RequestError("object_required", "тело запроса должно быть JSON-объектом "
                                                  "{\"features_source\": ..., \"tracks\": [...]}")
        source = payload.get("features_source")
        if source is None:
            raise RequestError("features_source_required", "нет поля features_source: откуда взяты признаки треков")
        if not isinstance(source, str) or source not in FEATURES_SOURCES:
            raise RequestError("features_source_invalid",
                               "features_source должно быть одним из: " + ", ".join(FEATURES_SOURCES))
        if "tracks" not in payload:
            raise RequestError("tracks_required", "нет поля tracks со списком треков")
        tracks = payload["tracks"]
        if not isinstance(tracks, list):
            raise RequestError("tracks_must_be_list", "tracks должно быть списком треков")
        if not tracks:
            raise RequestError("empty_tracks", "список tracks пустой")
        if len(tracks) > cfg["max_tracks"]:
            raise RequestError("too_many_tracks", f"треков {len(tracks)}, можно не больше {cfg['max_tracks']}")
        return tracks, source

    def _results(self, accepted, scores, use_model):
        mode = self.config["mode"]
        show_model = use_model and mode == "pilot"
        out = {}
        for r in accepted:
            rate, rate_known = self.genre_rate(r["track_genre"])
            if use_model:
                genre_known = r["track_genre"] in self.model["weights"]["genres"]
            else:
                genre_known = bool(rate_known)
            s = scores.get(r["row_id"])
            item = {
                "row_id": r["row_id"],
                "track_name": r["track_name"],
                "artists": r["artists"],
                "track_genre": r["track_genre"],
                "record_type": r["record_type"],
                "genre_known": genre_known,
                "score": round(s, 6) if show_model else None,
                "potential_hit": (s >= self.model["threshold"]) if show_model and genre_known else None,
                "rank_in_genre": None,
                "version_of_row": None,
                "genre_hit_rate": round(rate, 4) if rate is not None else None,
                "notes": [],
            }
            if use_model and not genre_known:
                item["notes"].append("жанр не знаком модели")
            if rate is not None and not rate_known:
                item["notes"].append("доли хитов для этого жанра нет, показана общая по train")
            out[r["row_id"]] = item

        if not show_model:
            return [out[r["row_id"]] for r in accepted]

        # порядок внутри жанра; версии стоят рядом со своей песней и в порядке не участвуют
        ordered = []
        genres = []
        for r in accepted:
            if r["track_genre"] not in genres:
                genres.append(r["track_genre"])
        for g in genres:
            rows = [r for r in accepted if r["track_genre"] == g]
            songs_by_key = {}
            for r in rows:
                if r["record_type"] == "песня":
                    songs_by_key.setdefault(song_key(r["track_name"]), r["row_id"])
            ranked, versions = [], {}
            for r in rows:
                parent = songs_by_key.get(song_key(r["track_name"]))
                if r["record_type"] == "версия" and parent is not None:
                    out[r["row_id"]]["version_of_row"] = parent
                    out[r["row_id"]]["notes"].append(f"версия песни из строки {parent}, с ней не сравнивается")
                    versions.setdefault(parent, []).append(r["row_id"])
                else:
                    ranked.append(r["row_id"])
            ranked.sort(key=lambda rid: (-scores[rid], rid))
            if len(ranked) == 1:
                out[ranked[0]]["notes"].append("в жанре один трек, сравнивать не с чем")
            else:
                for place, rid in enumerate(ranked, start=1):
                    out[rid]["rank_in_genre"] = place
            for rid in ranked:
                ordered.append(out[rid])
                ordered.extend(out[v] for v in versions.get(rid, []))
        return ordered


# ---------------- журнал и обратная связь ----------------
def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_record(http_status, body, raw_bytes, payload):
    """Запись для журнала без названий треков и имён исполнителей: только хеш тела запроса и счётчики."""
    rec = {"time": now_utc(), "http_status": http_status, "status": body.get("status"),
           "input_sha256": hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else None}
    if http_status != 200:
        rec["error"] = body.get("error")
    else:
        rec.update({"request_id": body["request_id"], "mode": body["mode"], "model": body["model"],
                    "counts": body["counts"]})
        fields = {}
        for rj in body["rejected"]:
            for e in rj.get("errors", []):
                fields[e["code"]] = fields.get(e["code"], 0) + 1
            if rj["reason"] != "invalid_fields":
                fields[rj["reason"]] = fields.get(rj["reason"], 0) + 1
        rec["rejected_reasons"] = fields
    source = payload.get("features_source") if isinstance(payload, dict) else None
    if isinstance(source, str) and source in FEATURES_SOURCES:
        rec["features_source"] = source  # пишется даже при ошибке запроса (вопрос Д1)
    return rec


_LOG_LOCK = threading.Lock()  # сервер многопоточный, строки журнала не должны перемешиваться


def append_jsonl(path, record):
    path = resolve(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _LOG_LOCK, open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def check_feedback(payload):
    """Обратная связь: какой трек музыкант выбрал и, если знает, какой стала популярность. (код, тело)."""
    if not isinstance(payload, dict):
        return 400, {"status": "invalid_request", "error": "object_required",
                     "message": "тело запроса должно быть JSON-объектом"}
    problems = []
    rid = payload.get("request_id")
    if not isinstance(rid, str) or not re.fullmatch(r"[0-9a-f]{1,64}", rid):
        problems.append("request_id: строка из ответа /rank")
    row = payload.get("row_id")
    if not isinstance(row, int) or isinstance(row, bool) or row < 1:
        problems.append("row_id: целое число от 1")
    if not isinstance(payload.get("chosen"), bool):
        problems.append("chosen: true или false")
    pop = payload.get("actual_popularity")
    if pop is not None and (not isinstance(pop, int) or isinstance(pop, bool) or not 0 <= pop <= 100):
        problems.append("actual_popularity: целое число 0–100 или не передавать")
    if problems:
        return 400, {"status": "invalid_request", "error": "invalid_field", "message": "; ".join(problems)}
    record = {"time": now_utc(), "request_id": rid, "row_id": row, "chosen": payload["chosen"],
              "actual_popularity": pop}
    return 200, {"status": "saved", "record": record}
