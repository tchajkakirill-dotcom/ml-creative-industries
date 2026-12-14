"""Сценарий задания 12 через HTTP: запросы музыкантов, их правки, решения дата-инженера, новая версия
словаря и повторный запрос с ней.

Запуск из папки задания:  python run_hitl.py
Нужна только стандартная библиотека. Сервер поднимается на свободном порту 127.0.0.1, журналы событий и решений
пишутся во временную папку, а их копии кладутся в results/.

Что получается:
  results/feedback_examples.json  — каждый шаг: запрос, код ответа и полный ответ;
  results/events_example.jsonl    — журнал действий музыкантов (без имён исполнителей);
  results/decisions_example.jsonl — решения дата-инженера с причинами;
  results/review_queue.json       — что принято, но идёт не в словарь, а к правилу и данным;
  results/state_check.json        — контрольные суммы модели, резерва и словаря 1.0 до и после: не должны меняться;
  results/run_hitl_output.txt     — то, что сценарий печатает;
  knowledge/genre_lexicon_1.1.json — словарь после принятых правок (config.json по-прежнему смотрит на 1.0).
"""
import copy
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from ranker import review
from ranker.core import Ranker, load_config, read_jsonl, resolve
from ranker.server import make_handler

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
WATCHED = ["model/model.json", "model/genre_rates.json", "knowledge/genre_lexicon_1.0.json"]
DATASET = os.path.join(HERE, "..", "zadanie-6-annotation", "data", "spotify_tracks_v1.1.csv")
ARTISTS = ["Drake", "DaBaby", "Kato", "Кипелов", "Eazy-E", "White Noise for Babies"]

LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def state():
    out = {p: sha(os.path.join(HERE, p)) for p in WATCHED}
    if os.path.exists(DATASET):
        out["zadanie-6-annotation/data/spotify_tracks_v1.1.csv"] = sha(DATASET)
    return out


class Server:
    def __init__(self, cfg):
        self.ranker = Ranker(cfg)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.ranker))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, method, path, body=None):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))


STEPS = []


def step(server, title, method, path, body=None, expect=200):
    status, resp = server.call(method, path, body)
    STEPS.append({"step": len(STEPS) + 1, "title": title, "request": {"method": method, "path": path, "body": body},
                  "http_status": status, "response": resp})
    mark = "ok" if status == expect else f"ОЖИДАЛСЯ {expect}"
    say(f"[{len(STEPS):>2}] {method} {path} -> {status} ({mark})  {title}")
    if status != expect:
        raise SystemExit(f"шаг {len(STEPS)}: код {status}, ждали {expect}: {json.dumps(resp, ensure_ascii=False)[:300]}")
    return resp


def cards(body, label=""):
    if label:
        say(f"      {label}")
    for c in body["results"]:
        hit = {True: "да", False: "нет", None: "—"}[c["potential_hit"]]
        place = c["rank_in_genre"] if c["rank_in_genre"] else (f"версия {c['version_of_row']}"
                                                                 if c["version_of_row"] else "—")
        say(f"      {c['row_id']}. {c['track_name'][:34]:<34} жанр {str(c['genre_used']):<11} ({c['genre_source']:<7}) "
            f"тип {c['record_type']:<6} ({c['record_type_source']:<4}) score {c['score']}  хит {hit:<3} место {place}"
            + (f"  предположений: {len(c['assumptions'])}" if c["assumptions"] else ""))
    for r in body["rejected"]:
        say(f"      {r['row_id']}. не в выдаче: {r['reason']} (решило: {r.get('decided_by', 'проверка')})")


def with_genre(rows, genre):
    out = copy.deepcopy(rows)
    for r in out:
        r.pop("track_id", None)  # модуль track_id не читает, в примерах его нет
        r["track_genre"] = genre
    return out


def plain(rows):
    return [{k: v for k, v in r.items() if k != "track_id"} for r in rows]


def reviewer(cfg, argv):
    buf = io.StringIO()
    try:
        result = review.run(argv, cfg=cfg, out=buf)
        say("      $ python -m ranker.review " + " ".join(a if " " not in a else f'"{a}"' for a in argv))
        for line in buf.getvalue().splitlines():
            say("        " + line)
        return result
    except review.ReviewError as e:
        say("      $ python -m ranker.review " + " ".join(a if " " not in a else f'"{a}"' for a in argv))
        say(f"        ошибка (код {e.code}): {e}")
        return e


def main():
    with open(os.path.join(HERE, "examples", "hitl_tracks.json"), encoding="utf-8") as f:
        hitl = json.load(f)
    with open(os.path.join(HERE, "examples", "extra_rows.json"), encoding="utf-8") as f:
        extra = json.load(f)
    with open(os.path.join(HERE, "examples", "tracks_example.csv"), encoding="utf-8") as f:
        eazy = list(csv.DictReader(f))

    before = state()
    tmp = tempfile.mkdtemp(prefix="hitl_")
    try:
        cfg = load_config()
        for k in ("log_file", "events_file", "decisions_file"):
            cfg[k] = os.path.join(tmp, os.path.basename(cfg[k]))

        with Server(cfg) as s:
            say("== Словарь 1.0, музыканты работают с выдачей")
            h = step(s, "состояние сервиса", "GET", "/health")
            say(f"      модель {h['status']}, словарь жанров {h['genre_lexicon']}")
            k = step(s, "какие знания использует модуль", "GET", "/knowledge")
            say(f"      жанров {len(k['genres'])}, синонимов {len(k['aliases'])}, правило {k['record_type_rule']['version']}")

            # 1. обычный запрос: жанр узнаётся по словарю, у карточек видны источники
            r1 = step(s, "Кипелов с жанром «Heavy Metal» и Eazy-E с «hardcore»", "POST", "/rank",
                      {"features_source": "in_dataset",
                       "tracks": with_genre(extra["kipelov"], "Heavy Metal") + plain(eazy[:2])})
            cards(r1)
            step(s, "музыкант выбрал трек 1", "POST", "/feedback",
                 {"request_id": r1["request_id"], "row_id": 1, "actor": "musician", "action": "select"})
            step(s, "музыкант не согласен с местом трека 4", "POST", "/feedback",
                 {"request_id": r1["request_id"], "row_id": 4, "actor": "musician", "action": "reject"})

            # 2. жанр «rap» не распознан -> музыкант исправляет на hip-hop
            r2 = step(s, "Drake, жанр написан «rap»", "POST", "/rank",
                      {"features_source": "in_dataset", "tracks": with_genre(hitl["drake"], "rap")})
            cards(r2, "до исправления:")
            say(f"      подсказки: {r2['results'][0].get('suggestions')}")
            c2 = step(s, "исправление: rap -> hip-hop для всех строк с «rap»", "POST", "/feedback",
                      {"request_id": r2["request_id"], "row_id": 1, "actor": "musician", "action": "correct",
                       "field": "track_genre", "proposed_value": "hip-hop", "scope": "same_genre_input"})
            say(f"      статус {c2['status']}, model_updated {c2['model_updated']}, "
                f"knowledge_updated {c2['knowledge_updated']}")
            cards(c2["updated_result"], "после исправления (updated_result):")

            # 3. жанр по-русски
            r3 = step(s, "DaBaby, жанр написан «хип-хоп»", "POST", "/rank",
                      {"features_source": "in_dataset", "tracks": with_genre(hitl["dababy"], "хип-хоп")})
            cards(r3, "до исправления:")
            c3 = step(s, "исправление: хип-хоп -> hip-hop", "POST", "/feedback",
                      {"request_id": r3["request_id"], "row_id": 1, "actor": "musician", "action": "correct",
                       "field": "track_genre", "proposed_value": "hip-hop", "scope": "same_genre_input"})
            cards(c3["updated_result"], "после исправления:")

            # 4. правило «тип записи» ошиблось (K011 из задания 6)
            kato = plain(hitl["kato"])
            r4 = step(s, "Kato: три трека про Pokémon", "POST", "/rank",
                      {"features_source": "in_dataset", "tracks": kato})
            cards(r4, "до исправления:")
            k011 = next(i for i, t in enumerate(kato, 1) if t["track_name"] == "Pokémon Theme Lofi")
            theme = next(i for i, t in enumerate(kato, 1) if t["track_name"] == "Pokémon Theme")
            c4 = step(s, "исправление: «Pokémon Theme Lofi» — версия песни «Pokémon Theme»", "POST", "/feedback",
                      {"request_id": r4["request_id"], "row_id": k011, "actor": "musician", "action": "correct",
                       "field": "record_type", "proposed_value": "версия", "version_of_row": theme})
            cards(c4["updated_result"], "после исправления:")

            # 5. отказ и эскалация: шум убран правилом, признаки из другой программы
            r5 = step(s, "признаки из другой программы: Кипелов и «Soft White Noise»", "POST", "/rank",
                      {"features_source": "other_tool",
                       "tracks": with_genre(extra["kipelov"][:1], "heavy-metal") + plain(extra["white_noise"])})
            cards(r5)
            say(f"      отказ: {r5['rejected'][0]['message']}")
            step(s, "музыкант сомневается, что это не музыка, и отправляет на проверку", "POST", "/feedback",
                 {"request_id": r5["request_id"], "row_id": 2, "actor": "musician", "action": "escalate",
                  "reason": "record_type_doubt"})

            # 6. чего система не позволяет
            say("== Отказы на действия")
            e1 = step(s, "исправить жанр на «rap» нельзя: такого жанра нет", "POST", "/feedback",
                      {"request_id": r2["request_id"], "row_id": 2, "actor": "musician", "action": "correct",
                       "field": "track_genre", "proposed_value": "rap"}, expect=400)
            say(f"      {e1['message']}")
            step(s, "дата-инженер не действует через API музыканта", "POST", "/feedback",
                 {"request_id": r1["request_id"], "row_id": 1, "actor": "data_engineer", "action": "select"}, expect=403)
            step(s, "выбрать трек, которого нет в выдаче, нельзя", "POST", "/feedback",
                 {"request_id": r5["request_id"], "row_id": 2, "actor": "musician", "action": "select"}, expect=400)
            step(s, "свободный текст не принимается", "POST", "/feedback",
                 {"request_id": r1["request_id"], "row_id": 1, "actor": "musician", "action": "reject",
                  "comment": "мне не нравится"}, expect=400)
            step(s, "неизвестный request_id", "POST", "/feedback",
                 {"request_id": "0000000000", "row_id": 1, "actor": "musician", "action": "select"}, expect=404)

        events = read_jsonl(cfg["events_file"])
        ev = {(e["request_id"], e["action"]): e["event_id"] for e in events}
        say("")
        say("== Дата-инженер разбирает журнал")
        reviewer(cfg, ["list"])
        reviewer(cfg, ["decide", ev[(r3["request_id"], "correct")], "accept", "--role", "musician",
                       "--reason", "сам себе принимаю"])
        reviewer(cfg, ["decide", ev[(r3["request_id"], "correct")], "accept", "--role", "data_engineer", "--reason",
                       "«хип-хоп» — это hip-hop по-русски, другой жанр тут не подразумевается; русских названий "
                       "в словаре 1.0 нет"])
        reviewer(cfg, ["decide", ev[(r2["request_id"], "correct")], "decline", "--role", "data_engineer", "--reason",
                       "рэп — манера исполнения, а не жанр из 113: он бывает и в hip-hop, и в других жанрах, один "
                       "синоним на всех был бы ошибкой. Исправление действует только в том запросе музыканта"])
        reviewer(cfg, ["decide", ev[(r4["request_id"], "correct")], "accept", "--role", "data_engineer", "--reason",
                       "по инструкции 1.2 Lofi-переработка известной темы — версия, так же разметил человек в "
                       "контроле 2 (K011). Правило сразу не меняю: в задании 6 «Lofi -> версия» испортило бы "
                       "больше, чем исправило, случай идёт в очередь к пересмотру правила"])
        reviewer(cfg, ["decide", ev[(r5["request_id"], "escalate")], "decline", "--role", "data_engineer", "--reason",
                       "правило сработало верно: в названии white noise и жанр sleep, по инструкции 1.2 это "
                       "«не музыка»; признаки это подтверждают: energy 0,005, instrumentalness 0,941"])
        reviewer(cfg, ["decide", ev[(r3["request_id"], "correct")], "decline", "--role", "data_engineer",
                       "--reason", "передумал, хочу отклонить"])
        reviewer(cfg, ["build-lexicon", "--overwrite"])
        reviewer(cfg, ["queue", "--out", "results/review_queue.json"])

        say("")
        say("== Словарь 1.1 включён явно (lexicon_file), те же запросы ещё раз")
        cfg11 = dict(cfg, lexicon_file="knowledge/genre_lexicon_1.1.json")
        with Server(cfg11) as s:
            h = step(s, "состояние сервиса со словарём 1.1", "GET", "/health")
            say(f"      словарь жанров {h['genre_lexicon']}")
            r6 = step(s, "DaBaby, «хип-хоп», словарь 1.1", "POST", "/rank",
                      {"features_source": "in_dataset", "tracks": with_genre(hitl["dababy"], "хип-хоп")})
            cards(r6)
            say(f"      источник жанра: {r6['results'][0]['sources']['genre']}")
            r7 = step(s, "Drake, «rap», словарь 1.1 (синоним отклонён)", "POST", "/rank",
                      {"features_source": "in_dataset", "tracks": with_genre(hitl["drake"], "rap")})
            cards(r7)

            say("== Музыканты смотрят, что стало с их действиями")
            for key, title in [((r2["request_id"], "correct"), "правка rap -> hip-hop"),
                               ((r3["request_id"], "correct"), "правка хип-хоп -> hip-hop"),
                               ((r5["request_id"], "escalate"), "проверка «Soft White Noise»"),
                               ((r1["request_id"], "select"), "выбор трека")]:
                st = step(s, title, "GET", f"/events/{ev[key]}")
                say(f"      {st['status']}: {st['meaning']}"
                    + (f" | причина: {st['decision']['reason']}" if st["decision"] else ""))
            r8 = step(s, "тот же «Soft White Noise» после решения", "POST", "/rank",
                      {"features_source": "other_tool", "tracks": plain(extra["white_noise"])})
            say(f"      {r8['status']}: {r8['rejected'][0]['reason']}, решило: {r8['rejected'][0]['decided_by']}")

        after = state()
        decisions = read_jsonl(cfg["decisions_file"])
        with open(cfg["events_file"], encoding="utf-8") as f:
            journal_text = f.read()
        with open(cfg["decisions_file"], encoding="utf-8") as f:
            journal_text += f.read()
        check = {
            "before": before,
            "after": after,
            "unchanged": before == after,
            "events": len(events),
            "events_by_status": {st: sum(1 for e in events if e["status"] == st)
                                 for st in ("recorded", "pending_review")},
            "decisions": len(decisions),
            "artist_names_in_journals": [a for a in ARTISTS if a in journal_text],
            "lexicon_1.1_sha256": sha(resolve("knowledge/genre_lexicon_1.1.json")),
            "model_updated_any": any(st["response"].get("model_updated") for st in STEPS
                                     if isinstance(st["response"], dict)),
        }
        say("")
        say("== Состояние данных")
        say(f"      модель, резерв, словарь 1.0{' и набор 1.1' if len(before) > 3 else ''} не изменились: "
            f"{check['unchanged']}")
        say(f"      событий {check['events']} ({check['events_by_status']}), решений {check['decisions']}")
        say(f"      имена исполнителей в журналах: {check['artist_names_in_journals'] or 'нет'}")
        assert check["unchanged"] and not check["artist_names_in_journals"] and not check["model_updated_any"]

        os.makedirs(RESULTS, exist_ok=True)
        dump(os.path.join(RESULTS, "feedback_examples.json"), STEPS)
        dump(os.path.join(RESULTS, "state_check.json"), check)
        shutil.copyfile(cfg["events_file"], os.path.join(RESULTS, "events_example.jsonl"))
        shutil.copyfile(cfg["decisions_file"], os.path.join(RESULTS, "decisions_example.jsonl"))
        with open(os.path.join(RESULTS, "run_hitl_output.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(LINES) + "\n")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def dump(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
