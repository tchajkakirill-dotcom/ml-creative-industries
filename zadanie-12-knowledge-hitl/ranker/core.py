"""Ядро модуля: запрос -> проверка -> словарь жанров -> правило «тип записи» -> модель C3 -> порядок -> карточки
с источниками; плюс обратная связь музыканта.

Основа — модуль задания 11, в задании 12 добавлено:
  * словарь жанров (knowledge/genre_lexicon_*.json) переводит то, как музыкант написал жанр, в жанр модели;
  * у каждой карточки видно, откуда взяты жанр и тип записи и на каких предположениях держится результат;
  * музыкант может выбрать трек, не согласиться, исправить жанр или тип записи, отправить трек на проверку.
    Исправление сразу пересчитывает только его выдачу. Общие знания и модель меняет не он: правка ждёт
    решения дата-инженера (ranker/review.py), а принятая правка попадает в следующую версию словаря или
    в очередь к правилу и данным.
HTTP здесь нет: Ranker.rank и Ranker.feedback принимают разобранный JSON и возвращают (код, тело).
Нужна только стандартная библиотека Python.
"""
import difflib
import hashlib
import json
import math
import os
import re
import threading
import uuid
from collections import OrderedDict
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
RECORD_TYPES = ["песня", "версия", "не музыка"]
RULE_INFO = {"name": "тип записи", "version": "1.2", "guideline": "zadanie-6-annotation/annotation_guideline.md",
             "code": "ranker/rules.py"}
RANGES_SOURCE = "минимум и максимум каждого признака на train набора 1.1"

ACTORS = {"musician": "музыкант — пользователь сервиса", "data_engineer": "дата-инженер — проверяет правки"}
ACTIONS = {
    "select": "выбрал этот трек",
    "reject": "не согласен с оценкой или местом трека",
    "correct": "исправляет жанр или тип записи",
    "escalate": "сомневается и просит проверить",
}
CORRECT_FIELDS = ["track_genre", "record_type"]
ESCALATE_REASONS = {
    "features_doubt": "сомневаюсь в признаках трека (шкалы, откуда взяты)",
    "record_type_doubt": "сомневаюсь в типе записи, который дало правило",
    "genre_doubt": "не знаю, какой жанр выбрать, или моего жанра нет",
    "score_doubt": "оценка кажется странной",
}
FEEDBACK_KEYS = {"request_id", "row_id", "actor", "action", "field", "proposed_value", "version_of_row", "scope",
                 "reason"}

TRUE_WORDS = {"true", "1", "да", "yes"}
FALSE_WORDS = {"false", "0", "нет", "no"}
FALLBACK_HASHED = ["overall", "genres", "features", "feature_ranges"]
NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")

NOTICE_PILOT = ("Экспериментально. В проверке модель в среднем угадывала порядок в 53,6 % пар треков одного "
                "исполнителя и одного жанра (пары с разницей популярности от 10 пунктов), случайный выбор дал бы "
                "50 %. Из треков с меткой «потенциальный хит» хитами оказалась примерно половина (precision 0,518). "
                "score — это оценка модели от 0 до 1 для сравнения треков внутри жанра, а не вероятность успеха. "
                "Известность исполнителя, продвижение и плейлисты модель не учитывает. Откуда взяты жанр и тип "
                "записи, написано в sources каждой карточки, а предположения — в assumptions.")
NOTICE_NORMAL = ("Модель не прошла пороги задания 8, поэтому в обычном режиме оценки и порядок скрыты. "
                 "Показаны проверка данных и доля хитов жанра по обучающей выборке.")
NOTICE_FALLBACK = ("Модель недоступна, порядок не рассчитан. Показана только доля хитов жанра по обучающей "
                   "выборке (у всех треков одного жанра она одинаковая, поэтому это не прогноз).")


class RequestError(Exception):
    """Ошибка всего запроса: дальше строк не идём."""

    def __init__(self, code, message, http_status=400, extra=None):
        super().__init__(message)
        self.code, self.message, self.http_status, self.extra = code, message, http_status, extra or {}

    def body(self):
        return {"status": "invalid_request", "error": self.code, "message": self.message, **self.extra}


def canonical_sha256(obj):
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    need = ["config_version", "host", "port", "mode", "max_tracks", "max_body_bytes", "max_text_chars",
            "model_file", "fallback_file", "expected_model_version", "lexicon_file", "log_file", "events_file",
            "decisions_file", "request_memory"]
    missing = [k for k in need if k not in cfg]
    if missing:
        raise ValueError(f"в {path} нет параметров: {', '.join(missing)}")
    if cfg["mode"] not in ("pilot", "normal"):
        raise ValueError("mode в конфигурации должен быть pilot или normal")
    for k in ("max_tracks", "max_body_bytes", "max_text_chars", "port", "request_memory"):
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


def normalize_genre(text):
    """Как сравнивается жанр: нижний регистр, пробелы по краям убраны, несколько пробелов подряд -> один."""
    return " ".join(str(text).lower().split())


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


# ---------------- загрузка модели, резерва и словаря ----------------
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


def load_lexicon(path, model_genres):
    """Словарь жанров. Проверяется, что он для тех же жанров, что у модели, и что синонимы ведут в эти жанры."""
    try:
        with open(path, encoding="utf-8") as f:
            lex = json.load(f)
        canonical = set(lex["canonical"])
        if model_genres and canonical != set(model_genres):
            return None, "жанры словаря не совпадают с жанрами модели"
        aliases = lex["aliases"]
        bad = [a for a, g in aliases.items() if g not in canonical or normalize_genre(a) != a]
        if bad:
            return None, f"в словаре {len(bad)} записей ведут не в жанр модели или записаны не в нормальной форме"
        if any(aliases.get(g) != g for g in canonical):
            return None, "в словаре нет записи «жанр -> он сам» для какого-то жанра"
        lex["file"] = os.path.relpath(path, MODULE_DIR).replace(os.sep, "/") if os.path.isabs(path) else path
        lex["sha256"] = file_sha256(path)
        str(lex["version"])
        return lex, None
    except FileNotFoundError:
        return None, "файл словаря жанров не найден"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return None, f"словарь жанров не читается: {type(e).__name__}"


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
    """Возвращает (нормализованная строка, список ошибок полей). Жанр здесь не распознаётся, только читается."""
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
        if self.model:
            self.genres = set(self.model["weights"]["genres"])
        else:
            self.genres = set(self.fallback["genres"]) if self.fallback else set()
        self.lexicon, self.lexicon_error = load_lexicon(resolve(config["lexicon_file"]), self.genres)
        # последние запросы держу в памяти, чтобы обратная связь ссылалась на них по request_id;
        # на диск треки не пишутся
        self._memory = OrderedDict()
        self._lock = threading.Lock()

    # ---------- знания ----------
    def knowledge(self):
        """Что модуль знает и откуда это (для GET /knowledge и блока knowledge в ответе)."""
        lex = self.lexicon
        return {
            "genre_lexicon": ({"version": lex["version"], "file": lex["file"], "sha256": lex["sha256"],
                               "genres": len(lex["canonical"]), "entries": len(lex["aliases"]),
                               "canonical_source": lex["canonical_source"]}
                              if lex else {"version": None, "error": self.lexicon_error}),
            "record_type_rule": RULE_INFO,
            "feature_ranges": RANGES_SOURCE,
            "model": self.model_info(),
        }

    def knowledge_full(self):
        body = self.knowledge()
        body["genres"] = sorted(self.genres)
        if self.lexicon:
            body["aliases"] = {a: g for a, g in self.lexicon["aliases"].items() if a != g}
            body["manual_aliases"] = self.lexicon["manual"]
            body["lexicon_changes"] = self.lexicon.get("changes", [])
        body["feature_ranges_values"] = self.ranges
        body["record_types"] = RECORD_TYPES
        return body

    def resolve_genre(self, text):
        """(жанр модели или None, откуда: input / lexicon / none, подсказки)."""
        t = normalize_genre(text)
        if t in self.genres:
            return t, "input", []
        if self.lexicon and t in self.lexicon["aliases"]:
            return self.lexicon["aliases"][t], "lexicon", []
        return None, "none", self.suggest(t)

    def suggest(self, t):
        pool = self.lexicon["aliases"] if self.lexicon else {g: g for g in self.genres}
        out = []
        for m in difflib.get_close_matches(t, list(pool), n=8, cutoff=0.6):
            if pool[m] not in out:
                out.append(pool[m])
        return out[:3]

    def health(self):
        if self.model:
            state = "ready"
        elif self.fallback and self.features:
            state = "fallback"
        else:
            state = "error"
        return {"status": state, "mode": self.config["mode"], "config_version": self.config["config_version"],
                "model": self.model_info(), "model_error": self.model_error, "fallback_error": self.fallback_error,
                "genre_lexicon": self.lexicon["version"] if self.lexicon else None,
                "lexicon_error": self.lexicon_error}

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

    # ---------- /rank ----------
    def rank(self, payload, request_id=None):
        """payload — разобранный JSON. Возвращает (http_status, body)."""
        try:
            tracks, source, overrides = self._check_request(payload)
        except RequestError as e:
            return e.http_status, e.body()
        if not self.features or (self.model is None and self.fallback is None):
            return 503, {"status": "error", "error": "service_unavailable",
                         "message": "сервис не готов к работе: не читаются ни модель, ни резервные данные",
                         "model_error": self.model_error, "fallback_error": self.fallback_error}
        request_id = request_id or uuid.uuid4().hex[:12]
        status, body = self._rank(tracks, source, overrides, request_id, revision=0)
        if status == 200:
            self._remember(request_id, tracks, source, overrides, body)
        return status, body

    def _rank(self, tracks, source, overrides, request_id, revision):
        cfg = self.config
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
            ov = overrides.get(i, {})
            row["genre_input"] = row.pop("track_genre")
            if "track_genre" in ov:
                genre, genre_source, suggestions = ov["track_genre"], "user", []
            else:
                genre, genre_source, suggestions = self.resolve_genre(row["genre_input"])
            row["track_genre"] = genre
            row["genre_source"], row["suggestions"] = genre_source, suggestions
            rule_kind = record_type(row["track_name"], row["album_name"], row["artists"],
                                    genre or normalize_genre(row["genre_input"]), row["speechiness"])
            kind, kind_source = (ov["record_type"], "user") if "record_type" in ov else (rule_kind, "rule")
            if kind == "не музыка":
                rejected.append({
                    "row_id": i, "reason": "not_music", "decided_by": kind_source,
                    "genre_used": genre,
                    "message": ("похоже на запись без музыки (речь, шум, звуки природы) по правилу 1.2, такие "
                                "записи не оцениваю. Если это ошибка, исправьте тип записи через /feedback"
                                if kind_source == "rule" else
                                "вы отметили эту запись как «не музыка», она убрана из выдачи"),
                })
                continue
            row.update({"row_id": i, "record_type": kind, "record_type_source": kind_source,
                        "rule_record_type": rule_kind, "user_version_of": ov.get("version_of_row")})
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

        results = self._results(accepted, scores, use_model, source)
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
        unknown = [r["row_id"] for r in results if r["genre_source"] == "none"]
        if unknown:
            warnings.append({"code": "unknown_genre", "rows": unknown,
                             "message": "жанр не найден ни среди жанров модели, ни в словаре: для этих треков нет "
                                        "жанровой части оценки и метки «потенциальный хит». Выберите жанр из "
                                        "подсказок или из GET /knowledge и исправьте его через /feedback"})
        by_user = sorted({r["row_id"] for r in results
                          if "user" in (r["genre_source"], r["record_type_source"])} |
                         {r["row_id"] for r in rejected if r.get("decided_by") == "user"})
        if by_user:
            warnings.append({"code": "user_corrections", "rows": by_user,
                             "message": "в выдаче есть исправления пользователя: они действуют только в этом "
                                        "запросе и в общие знания не входят, пока их не примет дата-инженер "
                                        "(статус правки — GET /events/<event_id>)"})
        if self.lexicon is None:
            warnings.append({"code": "lexicon_unavailable",
                             "message": f"словарь жанров не загружен ({self.lexicon_error}), жанр узнаётся только "
                                        f"по точному названию"})
        ignored = sorted(set(overrides) - {r["row_id"] for r in accepted} -
                         {r["row_id"] for r in rejected if r["reason"] == "not_music"})
        if ignored:
            warnings.append({"code": "override_not_applied", "rows": ignored,
                             "message": "для этих строк исправление не применено: строка не прошла проверку полей "
                                        "или повторяет другую строку"})

        if status == "rejected":
            notice = "Ни одна строка не прошла проверку, причины в списке rejected."
        elif not use_model:
            notice = NOTICE_FALLBACK
        else:
            notice = NOTICE_PILOT if cfg["mode"] == "pilot" else NOTICE_NORMAL
        body = {
            "request_id": request_id,
            "revision": revision,
            "status": status,
            "mode": cfg["mode"],
            "config_version": cfg["config_version"],
            "features_source": source,
            "knowledge": self.knowledge(),
            "model": self.model_info(None if use_model or not accepted else (fallback_reason or self.model_error)),
            "counts": {"received": len(tracks), "accepted": len(accepted), "rejected": len(rejected),
                       "based_on_assumptions": sum(1 for r in results if r["assumptions"])},
            "results": results,
            "rejected": rejected,
            "corrections_applied": [{"row_id": rid, **fields} for rid, fields in sorted(overrides.items())],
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
        overrides = self._check_overrides(payload.get("overrides", []), len(tracks))
        return tracks, source, overrides

    def _check_overrides(self, items, n_tracks):
        """overrides: [{"row_id": 2, "track_genre": "hip-hop"}, {"row_id": 3, "record_type": "версия",
        "version_of_row": 1}]. Возвращает {row_id: {поле: значение}}."""
        def fail(message, **extra):
            raise RequestError("invalid_override", message, extra=extra)

        if not isinstance(items, list):
            fail("overrides должно быть списком исправлений")
        if len(items) > 2 * n_tracks:
            fail(f"исправлений {len(items)}, а строк {n_tracks}")
        out = {}
        for k, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                fail(f"исправление {k}: нужен объект")
            extra = set(item) - {"row_id", "track_genre", "record_type", "version_of_row"}
            if extra:
                fail(f"исправление {k}: лишние поля {', '.join(sorted(map(str, extra)))}")
            rid = item.get("row_id")
            if not is_int(rid) or not 1 <= rid <= n_tracks:
                fail(f"исправление {k}: row_id — номер строки от 1 до {n_tracks}")
            if "track_genre" not in item and "record_type" not in item:
                fail(f"исправление {k}: нужно track_genre или record_type")
            fields = out.setdefault(rid, {})
            if "track_genre" in item:
                if "track_genre" in fields:
                    fail(f"для строки {rid} жанр исправлен дважды")
                g = self._genre_value(item["track_genre"], fail, f"исправление {k}")
                fields["track_genre"] = g
            if "record_type" in item:
                if "record_type" in fields:
                    fail(f"для строки {rid} тип записи исправлен дважды")
                fields["record_type"] = self._record_type_value(item["record_type"], fail, f"исправление {k}")
            if "version_of_row" in item:
                v = item["version_of_row"]
                if item.get("record_type") != "версия":
                    fail(f"исправление {k}: version_of_row указывается только вместе с record_type «версия»")
                if not is_int(v) or not 1 <= v <= n_tracks or v == rid:
                    fail(f"исправление {k}: version_of_row — номер другой строки этого запроса")
                fields["version_of_row"] = v
        return out

    def _genre_value(self, value, fail, where):
        if not isinstance(value, str) or not value.strip():
            fail(f"{where}: жанр — непустая строка")
        g, how, suggestions = self.resolve_genre(value)
        if g is None:
            hint = ("похожие: " + ", ".join(suggestions)) if suggestions else "похожих нет"
            fail(f"{where}: жанра «{value.strip()[:60]}» нет ни среди жанров модели, ни в словаре ({hint}). "
                 f"Список жанров — GET /knowledge. Если подходящего нет, отправьте трек на проверку: "
                 f"action escalate, reason genre_doubt", suggestions=suggestions)
        return g

    @staticmethod
    def _record_type_value(value, fail, where):
        if not isinstance(value, str) or value not in RECORD_TYPES:
            fail(f"{where}: тип записи — одно из: {', '.join(RECORD_TYPES)}")
        return value

    def _card_sources(self, r, use_model):
        lex = f"словарь жанров {self.lexicon['version']}" if self.lexicon else "словарь жанров"
        genre = {
            "input": "название совпало с жанром модели (жанры train набора 1.1)",
            "lexicon": f"{lex}: «{normalize_genre(r['genre_input'])}» -> {r['track_genre']}",
            "user": "исправление пользователя",
            "none": "жанр не найден ни среди жанров модели, ни в словаре",
        }[r["genre_source"]]
        if r["record_type_source"] == "rule":
            kind = f"правило «тип записи» {RULE_INFO['version']} (задание 6)"
        else:
            kind = f"исправление пользователя (правило {RULE_INFO['version']} дало «{r['rule_record_type']}»)"
        if not use_model:
            score = "модель недоступна, доля хитов жанра по train 1.1"
        elif self.config["mode"] == "normal":
            score = "модель C3 1.0 (оценка скрыта в обычном режиме)"
        else:
            score = f"модель C3 {self.model['model_version']}, данные {self.model['data_version']}"
            if r["track_genre"] is None:
                score += (", без жанровой поправки: с оценками треков известных жанров это число "
                          "сравнивать нельзя")
        return {"genre": genre, "record_type": kind, "score": score, "feature_ranges": RANGES_SOURCE}

    def _card_assumptions(self, r, source):
        out = []
        if r["genre_source"] == "none":
            out.append("жанр не распознан: оценка посчитана без жанровой поправки, метки «потенциальный хит» нет, "
                       "сравнение только с треками, где жанр написан так же")
        if r["genre_source"] == "user":
            out.append(f"жанр {r['track_genre']} указал пользователь, дата-инженер его не проверял")
        if r["record_type_source"] == "user":
            out.append(f"тип записи «{r['record_type']}» указал пользователь, правило дало «{r['rule_record_type']}»")
        if source in ("other_tool", "unknown"):
            out.append("признаки считаются в шкалах Spotify, но это не проверено")
        return out

    def _results(self, accepted, scores, use_model, source):
        mode = self.config["mode"]
        show_model = use_model and mode == "pilot"
        out = {}
        for r in accepted:
            genre = r["track_genre"]
            rate, rate_known = self.genre_rate(genre)
            genre_known = genre is not None
            s = scores.get(r["row_id"])
            item = {
                "row_id": r["row_id"],
                "track_name": r["track_name"],
                "artists": r["artists"],
                "genre_input": r["genre_input"],
                "genre_used": genre,
                "genre_source": r["genre_source"],
                "record_type": r["record_type"],
                "record_type_source": r["record_type_source"],
                "score": round(s, 6) if show_model else None,
                "potential_hit": (s >= self.model["threshold"]) if show_model and genre_known else None,
                "rank_in_genre": None,
                "version_of_row": None,
                "genre_hit_rate": round(rate, 4) if rate is not None else None,
                "sources": self._card_sources(r, use_model),
                "assumptions": self._card_assumptions(r, source),
                "notes": [],
            }
            if r["suggestions"] or r["genre_source"] == "none":
                item["suggestions"] = r["suggestions"]
            if rate is not None and not rate_known:
                item["notes"].append("доли хитов для этого жанра нет, показана общая по train")
            out[r["row_id"]] = item

        if not show_model:
            return [out[r["row_id"]] for r in accepted]

        # порядок внутри жанра; версии стоят рядом со своей песней и в порядке не участвуют.
        # Нераспознанный жанр — своя группа по тому, как он написан.
        def group(r):
            return r["track_genre"] if r["track_genre"] else "?" + normalize_genre(r["genre_input"])

        ordered, groups = [], []
        for r in accepted:
            if group(r) not in groups:
                groups.append(group(r))
        for g in groups:
            rows = [r for r in accepted if group(r) == g]
            songs = {r["row_id"] for r in rows if r["record_type"] == "песня"}
            songs_by_key = {}
            for r in rows:
                if r["record_type"] == "песня":
                    songs_by_key.setdefault(song_key(r["track_name"]), r["row_id"])
            ranked, versions = [], {}
            for r in rows:
                parent = None
                if r["record_type"] == "версия":
                    if r["user_version_of"] is not None:
                        if r["user_version_of"] in songs:
                            parent = r["user_version_of"]
                        else:
                            out[r["row_id"]]["notes"].append(
                                f"привязка к строке {r['user_version_of']} не сделана: там не песня этого жанра")
                    else:
                        parent = songs_by_key.get(song_key(r["track_name"]))
                if parent is not None:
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
                    same = [o for o in ranked if o != rid and round(scores[o], 6) == round(scores[rid], 6)]
                    if same:
                        out[rid]["notes"].append(f"оценка совпадает со строкой {same[0]}, место решил номер строки")
            for rid in ranked:
                ordered.append(out[rid])
                ordered.extend(out[v] for v in versions.get(rid, []))
        return ordered

    # ---------- память запросов ----------
    def _remember(self, request_id, tracks, source, overrides, body):
        with self._lock:
            self._memory[request_id] = {"tracks": tracks, "source": source, "overrides": overrides,
                                        "body": body, "revision": 0}
            while len(self._memory) > self.config["request_memory"]:
                self._memory.popitem(last=False)

    # ---------- /feedback ----------
    def feedback(self, payload):
        """Действие музыканта над карточкой. Возвращает (http_status, body, event или None).

        select / reject — записываются (recorded), выдача не меняется;
        correct — выдача этого запроса сразу пересчитывается с правкой, правка ждёт проверки (pending_review);
        escalate — трек уходит на проверку дата-инженеру (pending_review), выдача не меняется.
        Модель, словарь и данные здесь не меняются никогда.
        """
        try:
            fb = self._check_feedback(payload)
        except RequestError as e:
            return e.http_status, e.body(), None
        with self._lock:
            entry = self._memory.get(fb["request_id"])
            if entry is None:
                return 404, {"status": "invalid_request", "error": "unknown_request",
                             "message": f"запрос {fb['request_id']} не найден: сервер помнит последние "
                                        f"{self.config['request_memory']} запросов и забывает их после "
                                        f"перезапуска, отправьте /rank заново"}, None
            self._memory.move_to_end(fb["request_id"])
            try:
                card, rej = self._find_row(entry, fb)
                new_overrides = self._apply_correction(entry, fb, card, rej) if fb["action"] == "correct" else None
            except RequestError as e:
                return e.http_status, e.body(), None
            updated = None
            if new_overrides is not None:
                status, updated = self._rank(entry["tracks"], entry["source"], new_overrides, fb["request_id"],
                                             entry["revision"] + 1)
                if status != 200:
                    return status, updated, None
                entry["revision"] += 1
                entry["overrides"], entry["body"] = new_overrides, updated
            revision = entry["revision"]
            source = entry["source"]

        pending = fb["action"] in ("correct", "escalate")
        event = {
            "event_id": uuid.uuid4().hex[:12],
            "time": now_utc(),
            "request_id": fb["request_id"],
            "revision": revision,
            "row_id": fb["row_id"],
            "actor": fb["actor"],
            "action": fb["action"],
            "field": fb.get("field"),
            "value_before": fb.get("value_before"),
            "proposed_value": fb.get("proposed_value"),
            "version_of_row": fb.get("version_of_row"),
            "scope": fb.get("scope"),
            "rows_affected": fb.get("rows_affected", [fb["row_id"]]),
            "reason": fb.get("reason"),
            "status": "pending_review" if pending else "recorded",
            "knowledge_versions": {"genre_lexicon": self.lexicon["version"] if self.lexicon else None,
                                   "record_type_rule": RULE_INFO["version"],
                                   "model": self.model["model_version"] if self.model else None},
            "track": self._snapshot(card, rej, entry["tracks"][fb["row_id"] - 1], source) if pending else None,
        }
        body = {
            "status": event["status"],
            "event_id": event["event_id"],
            "request_id": fb["request_id"],
            "row_id": fb["row_id"],
            "action": fb["action"],
            "field": event["field"],
            "value_before": event["value_before"],
            "proposed_value": event["proposed_value"],
            "rows_affected": event["rows_affected"],
            "model_updated": False,
            "knowledge_updated": False,
            "what_changed": WHAT_CHANGED[fb["action"]],
            "next_step": NEXT_STEP[fb["action"]],
            "updated_result": updated,
        }
        return 200, body, event

    def _check_feedback(self, payload):
        def fail(code, message, http_status=400, **extra):
            raise RequestError(code, message, http_status, extra)

        if not isinstance(payload, dict):
            fail("object_required", "тело запроса должно быть JSON-объектом")
        extra = set(payload) - FEEDBACK_KEYS
        if extra:
            fail("unknown_field", f"лишние поля: {', '.join(sorted(map(str, extra)))}. Свободный текст не "
                                  f"принимается, чтобы в журнал не попали личные данные")
        actor = payload.get("actor")
        if actor == "data_engineer":
            fail("role_not_allowed", "через /feedback действует только музыкант. Дата-инженер принимает или "
                                     "отклоняет правки командой review.py", 403)
        if not isinstance(actor, str) or actor not in ACTORS:
            fail("invalid_actor", "actor: musician")
        rid = payload.get("request_id")
        if not isinstance(rid, str) or not re.fullmatch(r"[0-9a-f]{1,64}", rid):
            fail("invalid_field", "request_id: строка из ответа /rank")
        row = payload.get("row_id")
        if not is_int(row) or row < 1:
            fail("invalid_field", "row_id: целое число от 1")
        action = payload.get("action")
        if not isinstance(action, str) or action not in ACTIONS:
            fail("invalid_action", "action — одно из: " + ", ".join(ACTIONS))
        fb = {"request_id": rid, "row_id": row, "actor": actor, "action": action}
        allowed = {"request_id", "row_id", "actor", "action"}
        if action == "correct":
            allowed |= {"field", "proposed_value", "version_of_row", "scope"}
            field = payload.get("field")
            if not isinstance(field, str) or field not in CORRECT_FIELDS:
                fail("invalid_field", "field: track_genre или record_type")
            if "proposed_value" not in payload:
                fail("invalid_field", "proposed_value: новое значение поля")
            fb["field"], fb["proposed_value"] = field, payload["proposed_value"]
            scope = payload.get("scope", "row")
            if not isinstance(scope, str) or scope not in ("row", "same_genre_input") or (scope != "row" and field != "track_genre"):
                fail("invalid_field", "scope: row или same_genre_input (только для track_genre)")
            fb["scope"] = scope
            if "version_of_row" in payload:
                if field != "record_type":
                    fail("invalid_field", "version_of_row указывается только при исправлении record_type")
                fb["version_of_row"] = payload["version_of_row"]
        elif action == "escalate":
            allowed |= {"reason"}
            reason = payload.get("reason")
            if not isinstance(reason, str) or reason not in ESCALATE_REASONS:
                fail("invalid_field", "reason — одно из: " + ", ".join(ESCALATE_REASONS),
                     reasons=ESCALATE_REASONS)
            fb["reason"] = reason
        wrong = set(payload) - allowed
        if wrong:
            fail("invalid_field", f"для action={action} не нужны поля: {', '.join(sorted(wrong))}")
        return fb

    @staticmethod
    def _find_row(entry, fb):
        body = entry["body"]
        if fb["row_id"] > len(entry["tracks"]):
            raise RequestError("unknown_row", f"в запросе {len(entry['tracks'])} строк, строки {fb['row_id']} нет")
        card = next((c for c in body["results"] if c["row_id"] == fb["row_id"]), None)
        rej = next((r for r in body["rejected"] if r["row_id"] == fb["row_id"]), None)
        if card is None:
            if fb["action"] in ("select", "reject"):
                raise RequestError("row_not_ranked", f"строка {fb['row_id']} не попала в выдачу "
                                                     f"({rej['reason']}), выбирать нечего")
            if rej["reason"] != "not_music":
                raise RequestError("row_not_ranked", f"строка {fb['row_id']} не прошла проверку ({rej['reason']}): "
                                                     f"исправьте сами данные и отправьте /rank заново")
        return card, rej

    def _apply_correction(self, entry, fb, card, rej):
        def fail(message, **extra):
            raise RequestError("invalid_correction", message, extra=extra)

        overrides = {k: dict(v) for k, v in entry["overrides"].items()}
        rid = fb["row_id"]
        if fb["field"] == "track_genre":
            g = self._genre_value(fb["proposed_value"], fail, "proposed_value")
            before = card["genre_used"] if card else rej.get("genre_used")
            if g == before:
                fail(f"у строки {rid} жанр уже {g}, исправлять нечего")
            fb["value_before"], fb["proposed_value"] = before, g
            rows = [rid]
            if fb["scope"] == "same_genre_input":
                typed = normalize_genre(entry["tracks"][rid - 1]["track_genre"])
                usable = {c["row_id"] for c in entry["body"]["results"]} | {
                    r["row_id"] for r in entry["body"]["rejected"] if r["reason"] == "not_music"}
                rows = [i for i in sorted(usable) if normalize_genre(entry["tracks"][i - 1]["track_genre"]) == typed]
            for r in rows:
                overrides.setdefault(r, {})["track_genre"] = g
            fb["rows_affected"] = rows
        else:
            kind = self._record_type_value(fb["proposed_value"], fail, "proposed_value")
            before = card["record_type"] if card else "не музыка"
            v = fb.get("version_of_row")
            if v is not None and (kind != "версия" or not is_int(v) or not 1 <= v <= len(entry["tracks"])
                                  or v == rid):
                fail("version_of_row — номер другой строки этого запроса и только для типа «версия»")
            if kind == before and v is None:
                fail(f"у строки {rid} тип записи уже «{kind}», исправлять нечего")
            fb["value_before"] = before
            fields = overrides.setdefault(rid, {})
            fields["record_type"] = kind
            fields.pop("version_of_row", None)
            if v is not None:
                fields["version_of_row"] = v
        return overrides

    def _snapshot(self, card, rej, raw, source):
        """Что видит дата-инженер при проверке. Имени исполнителя нет: музыкант проверяет свои треки, и это
        может быть его настоящее имя."""
        snap = {"track_name": raw.get("track_name"), "album_name": raw.get("album_name"),
                "genre_input": raw.get("track_genre"), "features_source": source}
        if card:
            snap.update({k: card[k] for k in ("genre_used", "genre_source", "record_type", "record_type_source",
                                              "score", "potential_hit", "rank_in_genre")})
        else:
            snap.update({"genre_used": rej.get("genre_used"), "record_type": "не музыка",
                         "record_type_source": rej.get("decided_by"), "rejected": rej["reason"]})
        snap["features"] = {f: raw.get(f) for f in self.features}
        return snap


WHAT_CHANGED = {
    "select": "выбор записан, выдача не меняется",
    "reject": "несогласие записано, выдача не меняется, модель на нём не переобучается",
    "correct": "выдача этого запроса пересчитана с вашей правкой (updated_result, источник user); "
               "словарь, правило, данные и модель не изменены",
    "escalate": "трек передан на проверку, выдача не меняется до решения дата-инженера",
}
NEXT_STEP = {
    "select": "после выхода трека можно сообщить его популярность, это пойдёт в проверку модели",
    "reject": "дата-инженер увидит несогласие в журнале при разборе ошибок модели",
    "correct": "дата-инженер примет или отклонит правку с причиной (review.py); принятая правка попадёт "
               "в следующую версию словаря или в очередь к правилу и данным",
    "escalate": "дата-инженер откроет запись, сверится с инструкцией и ответит решением с причиной (review.py)",
}


# ---------------- журналы ----------------
def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_record(http_status, body, raw_bytes, payload):
    """Запись журнала запросов без названий треков и имён исполнителей: хеш тела запроса и счётчики."""
    rec = {"time": now_utc(), "http_status": http_status, "status": body.get("status"),
           "input_sha256": hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else None}
    if http_status != 200:
        rec["error"] = body.get("error")
    else:
        rec.update({"request_id": body["request_id"], "mode": body["mode"], "model": body["model"],
                    "genre_lexicon": body["knowledge"]["genre_lexicon"]["version"], "counts": body["counts"]})
        fields = {}
        for rj in body["rejected"]:
            for e in rj.get("errors", []):
                fields[e["code"]] = fields.get(e["code"], 0) + 1
            if rj["reason"] != "invalid_fields":
                fields[rj["reason"]] = fields.get(rj["reason"], 0) + 1
        rec["rejected_reasons"] = fields
        sources = {}
        for r in body["results"]:
            sources[r["genre_source"]] = sources.get(r["genre_source"], 0) + 1
        rec["genre_sources"] = sources
    source = payload.get("features_source") if isinstance(payload, dict) else None
    if isinstance(source, str) and source in FEATURES_SOURCES:
        rec["features_source"] = source
    return rec


_LOG_LOCK = threading.Lock()  # сервер многопоточный, строки журнала не должны перемешиваться


def append_jsonl(path, record):
    path = resolve(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _LOG_LOCK, open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path):
    path = resolve(path)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def event_status(cfg, event_id):
    """Что стало с действием музыканта: для GET /events/<event_id>. Карточку трека не отдаёт, только решение."""
    if not re.fullmatch(r"[0-9a-f]{1,64}", event_id):
        return 400, {"status": "invalid_request", "error": "invalid_field", "message": "event_id из ответа /feedback"}
    event = next((e for e in read_jsonl(cfg["events_file"]) if e["event_id"] == event_id), None)
    if event is None:
        return 404, {"status": "invalid_request", "error": "unknown_event", "message": f"события {event_id} нет"}
    decision = next((d for d in read_jsonl(cfg["decisions_file"]) if d["event_id"] == event_id), None)
    if decision is None:
        state = event["status"]
    else:
        state = "accepted" if decision["decision"] == "accept" else "declined"
    body = {k: event[k] for k in ("event_id", "time", "request_id", "row_id", "action", "field", "value_before",
                                  "proposed_value", "reason")}
    body["status"] = state
    body["decision"] = ({k: decision[k] for k in ("decision", "reason", "goes_to", "time")}
                        if decision else None)
    body["meaning"] = {
        "recorded": "записано, решения не требует",
        "pending_review": "ждёт решения дата-инженера, пока правка действует только в вашем запросе",
        "accepted": "принято: " + {"lexicon": "войдёт в следующую версию словаря жанров",
                                   "data": "войдёт в следующую версию данных",
                                   "rule": "случай передан на пересмотр правила «тип записи»",
                                   "check": "проблема подтверждена, передана в очередь проверки"
                                   }.get(decision["goes_to"] if decision else None, ""),
        "declined": "отклонено, причина в decision.reason; в общие знания и данные не идёт",
    }[state]
    return 200, body
