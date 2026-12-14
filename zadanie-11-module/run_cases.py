"""Прогон набора сложных входов через настоящий сервер модуля.

Запуск из папки задания:  python run_cases.py
Нужна только стандартная библиотека. Скрипт сам поднимает сервер на свободном порту (для случаев с испорченной
моделью — отдельный сервер с копией файлов во временной папке), отправляет запросы и сохраняет:
  results/api_examples.json — каждый запрос и полный фактический ответ;
  cases.md                  — таблица «ожидалось / получилось» по тем же ответам.
Журнал запросов при прогоне пишется во временную папку, одна его строка сохраняется в api_examples.json,
чтобы было видно, что в журнале нет названий треков.
"""
import copy
import csv
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer

from ranker.core import Ranker, load_config, resolve
from ranker.server import make_handler

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "examples")
S = "/rank"


def read_tracks():
    with open(os.path.join(EXAMPLES, "tracks_example.csv"), encoding="utf-8", newline="") as f:
        eazy = list(csv.DictReader(f))
    with open(os.path.join(EXAMPLES, "extra_rows.json"), encoding="utf-8") as f:
        extra = json.load(f)
    return eazy, extra["kipelov"], extra["white_noise"][0]


class Server:
    """Сервер модуля в отдельном потоке на свободном порту."""

    def __init__(self, cfg):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Ranker(cfg)))
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def request(self, method, path, body=None, raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        data = raw if raw is not None else (None if body is None else json.dumps(body, ensure_ascii=False).encode())
        conn.request(method, path, body=data, headers={"Content-Type": "application/json; charset=utf-8"})
        resp = conn.getresponse()
        status, text = resp.status, resp.read().decode("utf-8")
        conn.close()
        return status, json.loads(text)

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def outcome(status, body):
    """Короткая запись результата для таблицы."""
    if status != 200 or "counts" not in body:
        return f"{status}, {body.get('error') or body.get('status')}"
    c = body["counts"]
    parts = [f"200, {body['status']}", f"принято {c['accepted']} из {c['received']}"]
    reasons = sorted({e["code"] for r in body["rejected"] for e in r.get("errors", [])} |
                     {r["reason"] for r in body["rejected"] if r["reason"] != "invalid_fields"})
    if reasons:
        parts.append("отказы: " + ", ".join(reasons))
    warns = [w["code"] for w in body["warnings"]]
    if warns:
        parts.append("предупреждения: " + ", ".join(warns))
    return "; ".join(parts)


def got_code(status, body):
    return body.get("status") if status == 200 else body.get("error")


def run_cli(*args):
    p = subprocess.run([sys.executable, "-m", "ranker.cli", *args, "--no-log"], cwd=HERE, capture_output=True,
                       timeout=120)
    return p.returncode, json.loads(p.stdout.decode("utf-8"))


def run():
    base_cfg = load_config()
    tmp = tempfile.mkdtemp(prefix="ranker_cases_")
    cfg = dict(base_cfg, log_file=os.path.join(tmp, "requests.jsonl"),
               feedback_file=os.path.join(tmp, "feedback.jsonl"))
    eazy, kipelov, noise = read_tracks()
    one = eazy[1]  # It's On — обычная строка для мелких случаев
    other = eazy[3]  # Switchez — нормальная строка, чтобы запрос не превращался в rejected
    n_chars, n_tracks = base_cfg["max_text_chars"], base_cfg["max_tracks"]

    def with_(row, **changes):
        r = copy.deepcopy(row)
        r.update(changes)
        return r

    def without(row, field):
        r = copy.deepcopy(row)
        r.pop(field)
        return r

    def req(*tracks, source="in_dataset"):
        return {"features_source": source, "tracks": list(tracks)}

    texts = ("track_id", "artists", "track_name", "album_name", "track_genre")
    comma_row = {k: (v if k in texts else v.replace(".", ",")) for k, v in one.items()}
    numeric_row = dict(one)
    for k in ("danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
              "liveness", "valence", "tempo"):
        numeric_row[k] = float(one[k])
    for k in ("key", "mode", "duration_ms", "time_signature"):
        numeric_row[k] = int(one[k])
    numeric_row["explicit"] = True

    # тела, которые в api_examples.json записываются описанием, а не целиком
    big = {
        "too_many": (req(*[one] * (n_tracks + 1)), f"<{n_tracks + 1} копия строки It's On>"),
        "tracks_500_ok": (req(*([one] * (n_tracks - 1) + [other])),
                          f"<{n_tracks - 1} копий строки It's On и строка Switchez>"),
    }
    raw_bodies = {
        "broken_json": b'{"features_source": "in_dataset", "tracks": [',
        "not_utf8": '{"features_source": "unknown", "tracks": "я"}'.encode("cp1251"),
        "empty_body": b"",
        "huge_int_5000": b'{"features_source": "in_dataset", "tracks": [{"tempo": ' + b"9" * 5000 + b"}]}",
        "deep_nesting": b"[" * 200_000 + b"]" * 200_000,
        "body_too_large": b"x" * (base_cfg["max_body_bytes"] + 1),
    }

    # (id, что подаю, метод, путь, тело, ожидаемый код, ожидаемый статус или ошибка, почему так)
    cases = [
        ("normal", "7 треков Eazy-E из validation, значения строками, как из CSV", "POST", S, req(*eazy), 200, "ok",
         "Обычный сценарий: места внутри hardcore, ремикс сразу за оригиналом, у единственного трека funk места нет"),
        ("numbers_json", "та же строка It's On, числа JSON-числами, explicit = true", "POST", S, req(numeric_row),
         200, "ok", "Строка «0.771» и число 0.771 — одно и то же, оценка должна совпасть с normal"),
        ("decimal_comma", "та же строка с десятичной запятой («0,771»)", "POST", S, req(comma_row), 200, "ok",
         "Вместо «известного синонима» из методички: другая запись того же значения, запятая меняется на точку"),
        ("genre_case", "жанр « HardCore » с пробелами и заглавными", "POST", S,
         req(with_(one, track_genre=" HardCore ")), 200, "ok", "Тоже другая запись того же жанра"),
        ("cyrillic", "2 трека Кипелова (кириллица в названии и исполнителе)", "POST", S, req(*kipelov), 200, "ok",
         "Названия должны вернуться без порчи кодировки"),
        ("unknown_genre", "у It's On жанр заменён на phonk, которого нет среди 113 жанров train", "POST", S,
         req(with_(one, track_genre="phonk"), other), 200, "ok",
         "Аналог «неизвестного языка»: оценка без жанровой части, метки «потенциальный хит» нет, предупреждение"),
        ("source_unknown", "features_source = unknown", "POST", S, req(one, source="unknown"), 200, "ok",
         "Допущение Д1: если признаки не из Spotify, оценке верить нельзя, нужно предупредить"),
        ("not_music", "запись White Noise for Babies из исходного файла + обычный трек", "POST", S,
         req(noise, one), 200, "partial", "Белый шум не музыка, правило 1.2 из задания 6 его отсеивает"),
        ("out_of_range", "loudness = 5 дБ (в train максимум 3,156)", "POST", S, req(with_(one, loudness="5"), other),
         200, "partial", "Таких значений модель не видела, оценка была бы экстраполяцией"),
        ("missing_field", "нет столбца tempo", "POST", S, req(without(one, "tempo"), other), 200, "partial",
         "Без признака формулу не посчитать, подставлять среднее я не стал"),
        ("empty_text", "artists = «   » (одни пробелы)", "POST", S, req(with_(one, artists="   "), other), 200,
         "partial", "Пустая строка после обрезки пробелов — ошибка поля, а не трек без исполнителя"),
        ("bad_values", "track_name = 42, key = 2.5, explicit = «maybe», energy = «abc», tempo = «NaN»", "POST", S,
         req(with_(one, track_name=42, key=2.5, explicit="maybe", energy="abc", tempo="NaN"), other), 200, "partial",
         "Неверные типы: все ошибки строки сразу, чтобы не исправлять по одной"),
        ("bool_as_number", "danceability = true", "POST", S, req(with_(one, danceability=True), other), 200,
         "partial", "В Python true — это 1, но в числовом поле это явно ошибка ввода"),
        ("huge_int", "tempo = целое из 400 цифр", "POST", S, req(with_(one, tempo=10 ** 400), other), 200,
         "partial", "Число не помещается во float: отклоняется эта строка, остальные оцениваются"),
        ("text_300_ok", f"track_name ровно из {n_chars} символов", "POST", S,
         req(with_(one, track_name="a" * n_chars)), 200, "ok", "Граница лимита включена"),
        ("long_text", f"track_name из {n_chars + 1} символа", "POST", S,
         req(with_(one, track_name="a" * (n_chars + 1)), other), 200, "partial", "На символ больше лимита"),
        ("duplicates", "одна и та же строка два раза + Switchez", "POST", S, req(one, one, other), 200, "partial",
         "Полный дубль — это один трек, иначе он сам с собой делил бы места"),
        ("row_not_object", "в списке треков число вместо объекта", "POST", S, req(42, one), 200, "partial",
         "Ошибка одной строки не должна ронять весь запрос"),
        ("all_rejected", "обе строки с ошибками", "POST", S, req(without(one, "tempo"), noise), 200, "rejected",
         "Запрос правильный, но оценивать нечего: это статус, а не ошибка 400"),
        ("tracks_500_ok", f"ровно {n_tracks} треков", "POST", S, big["tracks_500_ok"][0], 200, "partial",
         "Граница лимита включена (почти все строки — дубли, поэтому partial)"),
        ("too_many", f"{n_tracks + 1} трек", "POST", S, big["too_many"][0], 400, "too_many_tracks",
         f"Лимит {n_tracks} из конфигурации; у самого большого исполнителя в validation (Моцарт) 305 треков"),
        ("empty_tracks", "tracks = []", "POST", S, req(), 400, "empty_tracks",
         "Пустой список — ошибка запроса, а не «ничего не нашлось»"),
        ("tracks_not_list", "tracks — объект, а не список", "POST", S, {"features_source": "in_dataset",
         "tracks": one}, 400, "tracks_must_be_list", "Один трек тоже передаётся списком"),
        ("no_tracks", "нет поля tracks", "POST", S, {"features_source": "in_dataset"}, 400, "tracks_required",
         "Без треков отвечать не на что"),
        ("empty_object", "тело {}", "POST", S, {}, 400, "features_source_required",
         "Первым проверяется features_source"),
        ("no_source", "нет поля features_source", "POST", S, {"tracks": [one]}, 400, "features_source_required",
         "Вопрос «откуда признаки» обязателен, по нему проверяется Д1"),
        ("bad_source", "features_source = «из головы»", "POST", S, req(one, source="из головы"), 400,
         "features_source_invalid", "Только четыре значения из контракта"),
        ("source_is_list", "features_source = [\"in_dataset\"]", "POST", S,
         {"features_source": ["in_dataset"], "tracks": [one]}, 400, "features_source_invalid",
         "Не строка, поэтому тоже 400, а не обрыв соединения"),
        ("array_body", "тело — массив треков без объекта", "POST", S, [one], 400, "object_required",
         "Нужен объект с features_source и tracks"),
        ("number_body", "тело — число 42", "POST", S, 42, 400, "object_required", "То же"),
        ("broken_json", "тело — обрезанный JSON", "POST", S, raw_bodies["broken_json"], 400, "invalid_json",
         "Не разбирается"),
        ("not_utf8", "тело в cp1251", "POST", S, raw_bodies["not_utf8"], 400, "invalid_json",
         "Кодировка только UTF-8"),
        ("empty_body", "пустое тело", "POST", S, raw_bodies["empty_body"], 400, "invalid_json", "Нечего разбирать"),
        ("huge_int_5000", "в JSON целое из 5000 цифр", "POST", S, raw_bodies["huge_int_5000"], 400, "invalid_json",
         "Python не читает целые длиннее 4300 цифр, ответ должен быть 400"),
        ("deep_nesting", "200 000 вложенных скобок [[[...]]]", "POST", S, raw_bodies["deep_nesting"], 400,
         "invalid_json", "Слишком глубокая вложенность, ответ должен быть 400"),
        ("body_too_large", "тело больше 1 000 000 байт", "POST", S, raw_bodies["body_too_large"], 413,
         "body_too_large", "Лимит тела из конфигурации, разбирать такое тело я не начинаю"),
        ("query_string", "POST /rank?debug=1", "POST", S + "?debug=1", req(one), 200, "ok",
         "Параметры в адресе не используются и не мешают"),
        ("unknown_path", "POST /predict", "POST", "/predict", req(one), 404, "not_found", "Такого адреса нет"),
        ("wrong_method", "GET /rank", "GET", S, None, 405, "method_not_allowed", "/rank только для POST"),
        ("put_method", "PUT /rank", "PUT", S, req(one), 405, "method_not_allowed", "То же для других методов"),
        ("post_health", "POST /health", "POST", "/health", None, 405, "method_not_allowed", "/health только GET"),
        ("health", "GET /health", "GET", "/health", None, 200, "ready", "Модель загружена"),
    ]

    examples, rows = [], []
    first_request_id = None
    srv = Server(cfg)
    try:
        for cid, what, method, path, body, exp_code, exp_status, basis in cases:
            raw = body if isinstance(body, bytes) else None
            status, resp = srv.request(method, path, body=None if raw is not None else body, raw=raw)
            if cid == "normal":
                first_request_id = resp["request_id"]
            if raw is not None:
                shown = f"<{len(raw)} байт, начало: {raw[:60]!r}>"
            elif cid in big:
                shown = {"features_source": "in_dataset", "tracks": big[cid][1]}
            else:
                shown = body
            examples.append({"case": cid, "what": what, "request": {"method": method, "path": path, "body": shown},
                             "http_status": status, "output": resp})
            got = got_code(status, resp)
            rows.append((cid, what, f"{exp_code}, {exp_status}", outcome(status, resp),
                         status == exp_code and got == exp_status, basis))

        for cid, what, body, exp_code, exp_status, basis in [
            ("feedback", "музыкант выбрал трек из строки 4 ответа normal",
             {"request_id": first_request_id, "row_id": 4, "chosen": True}, 200, "saved",
             "Обратная связь из схемы задания 10"),
            ("feedback_bad", "chosen = «да», row_id = 0", {"request_id": first_request_id, "row_id": 0,
             "chosen": "да"}, 400, "invalid_field", "Ошибки полей обратной связи"),
        ]:
            status, resp = srv.request("POST", "/feedback", body=body)
            examples.append({"case": cid, "what": what, "request": {"method": "POST", "path": "/feedback",
                             "body": body}, "http_status": status, "output": resp})
            rows.append((cid, what, f"{exp_code}, {exp_status}", f"{status}, {got_code(status, resp)}",
                         status == exp_code and got_code(status, resp) == exp_status, basis))
    finally:
        srv.stop()

    with open(cfg["log_file"], encoding="utf-8") as f:
        log_lines = [json.loads(x) for x in f]
    first_log = next(x for x in log_lines if x.get("request_id") == first_request_id)

    def one_request(case_cfg, cid, what, exp, check, basis):
        srv = Server(case_cfg)
        try:
            status, resp = srv.request("POST", S, body=req(*eazy))
            h_status, h_resp = srv.request("GET", "/health")
        finally:
            srv.stop()
        examples.append({"case": cid, "what": what, "request": {"method": "POST", "path": S, "body": req(*eazy)},
                         "http_status": status, "output": resp, "health": {"http_status": h_status,
                                                                            "output": h_resp}})
        rows.append((cid, what, exp, outcome(status, resp) + f"; /health: {h_status}, {h_resp['status']}",
                     check(status, resp, h_status), basis))

    # обычный режим: другая конфигурация (новая версия 1.0-normal)
    one_request(dict(cfg, mode="normal", config_version="1.0-normal"), "normal_mode",
                "7 треков Eazy-E, конфигурация mode = normal", "200, ok, оценки и порядок скрыты",
                lambda s, r, h: s == 200 and r["status"] == "ok" and h == 200 and all(
                    x["score"] is None and x["rank_in_genre"] is None for x in r["results"]),
                "Модель не прошла пороги задания 8, в обычном режиме порядок не показывается")

    # испорченная модель -> резервный путь; испорчено всё -> 503
    broken = os.path.join(tmp, "broken")
    os.makedirs(broken)
    shutil.copy(resolve(base_cfg["model_file"]), os.path.join(broken, "model.json"))
    shutil.copy(resolve(base_cfg["fallback_file"]), os.path.join(broken, "genre_rates.json"))
    with open(os.path.join(broken, "model.json"), encoding="utf-8") as f:
        m = json.load(f)
    m["weights"]["coef"][0] += 0.5  # «испорченный» коэффициент: хеш весов больше не совпадает
    with open(os.path.join(broken, "model.json"), "w", encoding="utf-8") as f:
        json.dump(m, f)
    fb_cfg = dict(cfg, model_file=os.path.join(broken, "model.json"),
                  fallback_file=os.path.join(broken, "genre_rates.json"))
    one_request(fb_cfg, "fallback", "7 треков Eazy-E, в model.json изменён один коэффициент",
                "200, fallback, без оценок и порядка",
                lambda s, r, h: s == 200 and r["status"] == "fallback" and h == 200 and all(
                    x["score"] is None and x["rank_in_genre"] is None for x in r["results"]),
                "Резервный путь C1 из задания 10: доля хитов жанра вместо прогноза")
    with open(os.path.join(broken, "genre_rates.json"), "w", encoding="utf-8") as f:
        f.write("{")
    one_request(fb_cfg, "service_unavailable", "то же, но испорчен ещё и genre_rates.json",
                "503, service_unavailable", lambda s, r, h: s == 503 and r.get("error") == "service_unavailable"
                and h == 503, "Статус error из задания 10: работать не на чем")

    # вторая точка входа: командная строка
    _, normal_body = next((e["http_status"], e["output"]) for e in examples if e["case"] == "normal")
    normal_scores = [r["score"] for r in normal_body["results"]]
    cp1251 = os.path.join(tmp, "tracks_cp1251.csv")
    with open(os.path.join(EXAMPLES, "tracks_example_excel.csv"), encoding="utf-8") as f:
        text = f.read()
    with open(cp1251, "w", encoding="cp1251", newline="") as f:
        f.write(text)
    binary = os.path.join(tmp, "not_a_table.csv")
    with open(binary, "wb") as f:
        f.write(bytes([0x98, 0xff, 0x00, 0x81]) * 64)
    cli_cases = [
        ("cli_excel_csv", "examples/tracks_example_excel.csv («;» и запятая, UTF-8)",
         ["examples/tracks_example_excel.csv", "--source", "in_dataset"], "код 0, оценки как в normal",
         lambda c, b: c == 0 and [r["score"] for r in b["results"]] == normal_scores,
         "Вторая точка входа; так сохраняет «CSV UTF-8» в русском Excel"),
        ("cli_cp1251_csv", "тот же файл, пересохранённый в cp1251",
         [cp1251, "--source", "in_dataset"], "код 0, оценки как в normal",
         lambda c, b: c == 0 and [r["score"] for r in b["results"]] == normal_scores,
         "Обычный «CSV (разделитель — точка с запятой)» в русском Excel сохраняется в cp1251"),
        ("cli_missing_file", "несуществующий файл", ["examples/нет_такого.csv", "--source", "in_dataset"],
         "код 1, file_error", lambda c, b: c == 1 and b.get("error") == "file_error",
         "Понятная ошибка вместо трейсбэка"),
        ("cli_binary_file", "вместо CSV двоичный файл (байты, которых нет ни в UTF-8, ни в cp1251)",
         [binary, "--source", "in_dataset"], "код 1, invalid_csv",
         lambda c, b: c == 1 and b.get("error") == "invalid_csv", "Понятная ошибка вместо трейсбэка"),
    ]
    for cid, what, args, exp, check, basis in cli_cases:
        code, body = run_cli(*args)
        names = {cp1251: "<временный файл tracks_cp1251.csv>", binary: "<временный двоичный файл not_a_table.csv>"}
        shown_args = [names.get(a, a) for a in args]
        examples.append({"case": cid, "what": what, "request": {"command": ["python", "-m", "ranker.cli",
                         *shown_args, "--no-log"]}, "exit_code": code, "output": body})
        rows.append((cid, what, exp, f"код {code}, " + (body.get("status") if code == 0 else body.get("error"))
                     + ("" if code else (", оценки совпали" if check(code, body) else ", оценки НЕ совпали")),
                     check(code, body), basis))

    with open(resolve(base_cfg["model_file"]), encoding="utf-8") as f:
        model = json.load(f)
    described = sorted(list(big) + list(raw_bodies))
    out = {
        "generated_by": "run_cases.py",
        "model": {"name": model["name"], "model_version": model["model_version"],
                  "data_version": model["data_version"], "data_sha256": model["data_sha256"],
                  "weights_sha256": model["weights_sha256"]},
        "prompt_template": None,
        "context_source": "только признаки из запроса; внешних моделей и поиска нет",
        "config": {k: base_cfg[k] for k in ("config_version", "mode", "max_tracks", "max_body_bytes",
                                            "max_text_chars")},
        "python": sys.version.split()[0],
        "note": ("Ответы (output) сохранены полностью, без сокращений. Тела запросов тоже полные, кроме случаев "
                 + ", ".join(described) + ": там тело слишком большое или не текст, поэтому вместо него записано "
                 "описание. Временный CSV в cp1251 создаётся из tracks_example_excel.csv, двоичный файл для cli_binary_file — "
                 "256 байт из повторённых 98 ff 00 81. request_id случайный и "
                 "меняется от прогона к прогону."),
        "log_line_example": first_log,
        "cases": examples,
    }
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "api_examples.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    write_cases_md(rows)
    shutil.rmtree(tmp, ignore_errors=True)
    bad = [r[0] for r in rows if not r[4]]
    print(f"случаев: {len(rows)}, совпало с ожиданием: {len(rows) - len(bad)}")
    if bad:
        print("не совпало:", ", ".join(bad))
    return 0 if not bad else 1


def write_cases_md(rows):
    lines = [
        "# Набор сложных входов",
        "",
        "Таблицу пишет `run_cases.py`. Колонка «Ожидалось» задана в скрипте заранее, «Получилось» — код и статус "
        "из настоящего ответа сервера (или командной строки). Полные ответы лежат в "
        "[results/api_examples.json](results/api_examples.json) под тем же id.",
        "",
        "В методичке среди сложных входов есть синоним и незнакомый язык. У меня на вход идут числа и жанр, "
        "поэтому вместо синонима я проверяю другую запись того же значения (запятая, регистр жанра, число "
        "строкой), а вместо языка незнакомый жанр.",
        "",
        "| id | Вход | Ожидалось | Получилось | Совпало | Почему так |",
        "|---|---|---|---|---|---|",
    ]
    for cid, what, exp, got, ok, basis in rows:
        lines.append(f"| {cid} | {what} | {exp} | {got} | {'да' if ok else 'НЕТ'} | {basis} |")
    lines += [
        "",
        "Модуль ничего не генерирует и промпта у него нет, поэтому случаев с выдуманными фактами и конфликтующими "
        "инструкциями тут нет.",
        "",
    ]
    with open(os.path.join(HERE, "cases.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    sys.exit(run())
