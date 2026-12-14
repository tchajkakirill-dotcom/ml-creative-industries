"""Проверка правок дата-инженером (роль из задания 2: «проверяет качество данных»).

Запуск из папки zadanie-12-knowledge-hitl:
  python -m ranker.review list [--all]                      — правки и эскалации, которые ждут решения
  python -m ranker.review show EVENT_ID                     — одно событие целиком, с карточкой трека
  python -m ranker.review decide EVENT_ID accept|decline --role data_engineer --reason "почему"
  python -m ranker.review build-lexicon [--version 1.1]     — новая версия словаря из принятых синонимов
  python -m ranker.review queue                             — принятое, что идёт не в словарь, а к правилу и данным

Что значит «принять» — зависит от правки:
  * жанр, написанный так, как словарь не знает («хип-хоп» -> hip-hop), — синоним для следующей версии словаря;
  * жанр трека, который словарь распознал, но музыкант считает другим, — исправление метки в следующей версии
    данных (идёт через разметку задания 6, а не сразу в набор);
  * тип записи — случай для пересмотра правила (следующая версия после 1.2), само правило не меняется;
  * эскалация — подтверждённая проблема, идёт в ту же очередь.
Модель здесь не переобучается и текущий словарь не меняется: build-lexicon пишет новый файл, а включить его
можно только явно, сменив lexicon_file в config.json.
"""
import argparse
import json
import os
import sys
import uuid

from .core import DEFAULT_CONFIG, append_jsonl, load_config, normalize_genre, now_utc, read_jsonl, resolve

MIN_REASON = 10
MAX_ALIAS = 40


class ReviewError(Exception):
    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


def load_state(cfg):
    events = read_jsonl(cfg["events_file"])
    decisions = read_jsonl(cfg["decisions_file"])
    decided = {d["event_id"]: d for d in decisions}
    return events, decisions, decided


def load_lexicon_raw(path):
    try:
        with open(resolve(path), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise ReviewError(f"словарь {path} не читается: {type(e).__name__}")


def alias_ok(alias):
    """Синоним жанра: есть буквы и не длиннее MAX_ALIAS символов."""
    return 1 <= len(alias) <= MAX_ALIAS and any(ch.isalpha() for ch in alias)


def where_it_goes(event, lexicon):
    """Куда пойдёт правка, если её принять: (lexicon | data | rule | check, описание изменения)."""
    track = event.get("track") or {}
    if event["action"] == "correct" and event["field"] == "track_genre":
        # синоним — только если модуль не распознал жанр, когда музыкант видел карточку
        # (смотрю на событие, а не на словарь, который включён сейчас)
        if track.get("genre_source") == "none":
            return "lexicon", {"alias": normalize_genre(track.get("genre_input", "")),
                               "genre": event["proposed_value"]}
        return "data", {"field": "track_genre", "from": event["value_before"], "to": event["proposed_value"]}
    if event["action"] == "correct" and event["field"] == "record_type":
        return "rule", {"field": "record_type", "from": event["value_before"], "to": event["proposed_value"],
                        "rule_version": event["knowledge_versions"]["record_type_rule"]}
    return "check", {"reason": event.get("reason")}


GOES_TO_TEXT = {
    "lexicon": "синоним для следующей версии словаря жанров",
    "data": "исправление жанра трека для следующей версии данных",
    "rule": "случай для пересмотра правила «тип записи»",
    "check": "подтверждённая проблема, в очередь проверки",
}


def cmd_list(cfg, args, out):
    events, _, decided = load_state(cfg)
    rows = [e for e in events if e["status"] == "pending_review" and (args.all or e["event_id"] not in decided)]
    if not rows:
        print("нет событий, которые ждут решения", file=out)
    for e in rows:
        d = decided.get(e["event_id"])
        what = (f"{e['field']}: {e['value_before'] or '(нет)'} -> {e['proposed_value']}" if e["action"] == "correct"
                else f"reason: {e['reason']}")
        state = f"решено: {d['decision']}" if d else "ждёт решения"
        print(f"{e['event_id']}  {e['action']:<8}  {e['track']['track_name'][:40]:<40}  {what}  [{state}]", file=out)
    return rows


def cmd_show(cfg, args, out):
    events, _, decided = load_state(cfg)
    e = next((x for x in events if x["event_id"] == args.event_id), None)
    if e is None:
        raise ReviewError(f"события {args.event_id} нет в журнале")
    print(json.dumps({"event": e, "decision": decided.get(e["event_id"])}, ensure_ascii=False, indent=1), file=out)
    return e


def cmd_decide(cfg, args, out):
    if args.role != "data_engineer":
        raise ReviewError("принять или отклонить правку может только роль data_engineer", code=3)
    reason = (args.reason or "").strip()
    if len(reason) < MIN_REASON:
        raise ReviewError(f"нужна причина решения, хотя бы {MIN_REASON} символов: её увидит музыкант и "
                          f"следующий проверяющий")
    events, _, decided = load_state(cfg)
    e = next((x for x in events if x["event_id"] == args.event_id), None)
    if e is None:
        raise ReviewError(f"события {args.event_id} нет в журнале")
    if e["status"] != "pending_review":
        raise ReviewError(f"событие {args.event_id} — {e['action']}, оно не требует решения")
    if e["event_id"] in decided:
        raise ReviewError(f"по событию {args.event_id} уже есть решение {decided[e['event_id']]['decision_id']}; "
                          f"чтобы пересмотреть, нужно новое событие")
    lexicon = load_lexicon_raw(cfg["lexicon_file"])
    goes_to, change = where_it_goes(e, lexicon)
    if args.decision == "accept" and goes_to == "lexicon" and not alias_ok(change["alias"]):
        raise ReviewError(f"«{change['alias'][:60]}» не похоже на название жанра, синонимом его принять нельзя; "
                          f"правку можно только отклонить")
    decision = {
        "decision_id": uuid.uuid4().hex[:12],
        "time": now_utc(),
        "event_id": e["event_id"],
        "role": args.role,
        "decision": args.decision,
        "reason": reason,
        "goes_to": goes_to if args.decision == "accept" else None,
        "change": change if args.decision == "accept" else None,
        "lexicon_version_at_review": lexicon["version"],
    }
    append_jsonl(cfg["decisions_file"], decision)
    if args.decision == "accept":
        print(f"принято: {GOES_TO_TEXT[goes_to]} ({json.dumps(change, ensure_ascii=False)})", file=out)
    else:
        print("отклонено, в знания и данные не идёт", file=out)
    return decision


def next_version(version):
    major, minor = str(version).split(".")[:2]
    return f"{major}.{int(minor) + 1}"


def cmd_build_lexicon(cfg, args, out):
    _, decisions, _ = load_state(cfg)
    base = load_lexicon_raw(cfg["lexicon_file"])
    version = args.version or next_version(base["version"])
    accepted = [d for d in decisions if d["decision"] == "accept" and d["goes_to"] == "lexicon"]
    if not accepted:
        raise ReviewError("принятых синонимов нет, новая версия словаря не нужна")
    lex = json.loads(json.dumps(base))
    changes = []
    for d in accepted:
        alias, genre = d["change"]["alias"], d["change"]["genre"]
        if not alias_ok(alias):
            raise ReviewError(f"«{alias[:60]}» не похоже на название жанра (нужны буквы, до {MAX_ALIAS} символов): "
                              f"решение {d['decision_id']} надо пересмотреть")
        if genre not in lex["canonical"]:
            raise ReviewError(f"синоним «{alias}» ведёт в {genre}, такого жанра у модели нет")
        if lex["aliases"].get(alias, genre) != genre:
            raise ReviewError(f"«{alias}» уже ведёт в {lex['aliases'][alias]}, а решение {d['decision_id']} — "
                              f"в {genre}: нужно разобраться вручную")
        if alias in lex["aliases"]:
            continue
        lex["aliases"][alias] = genre
        changes.append({"version": version, "alias": alias, "genre": genre, "event_id": d["event_id"],
                        "decision_id": d["decision_id"], "reason": d["reason"]})
        lex["manual"][alias] = {"genre": genre, "reason": d["reason"] + f" (решение {d['decision_id']})"}
    if not changes:
        raise ReviewError("все принятые синонимы уже есть в словаре")
    lex["version"] = version
    lex["aliases"] = dict(sorted(lex["aliases"].items()))
    lex["based_on"] = {"version": base["version"], "file": cfg["lexicon_file"]}
    lex["changes"] = base.get("changes", []) + changes
    path = resolve(args.out or os.path.join("knowledge", f"genre_lexicon_{version}.json"))
    if os.path.exists(path) and not args.overwrite:
        raise ReviewError(f"{path} уже есть; версии словаря не перезаписываются (или --overwrite)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(lex, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"словарь {version}: добавлено {len(changes)} ({', '.join(c['alias'] for c in changes)}). "
          f"Включается вручную: lexicon_file в config.json", file=out)
    return lex


def cmd_queue(cfg, args, out):
    events, decisions, _ = load_state(cfg)
    by_id = {e["event_id"]: e for e in events}
    queue = {"rule": [], "data": [], "check": []}
    for d in decisions:
        if d["decision"] != "accept" or d["goes_to"] == "lexicon":
            continue
        e = by_id.get(d["event_id"], {})
        queue[d["goes_to"]].append({"decision_id": d["decision_id"], "event_id": d["event_id"],
                                    "change": d["change"], "reason": d["reason"], "track": e.get("track")})
    body = {"time": now_utc(), "note": "очередь не применяется автоматически: правило пересматривается по "
                                       "инструкции задания 6, данные — новой версией набора с повторной проверкой "
                                       "split и метрик", **queue}
    if args.out:
        path = resolve(args.out)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(body, f, ensure_ascii=False, indent=1)
            f.write("\n")
    print(f"к правилу: {len(queue['rule'])}, к данным: {len(queue['data'])}, проверить: {len(queue['check'])}",
          file=out)
    return body


def build_parser():
    p = argparse.ArgumentParser(prog="python -m ranker.review", description="Решения дата-инженера по правкам")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("list")
    s.add_argument("--all", action="store_true", help="показать и уже решённые")
    s = sub.add_parser("show")
    s.add_argument("event_id")
    s = sub.add_parser("decide")
    s.add_argument("event_id")
    s.add_argument("decision", choices=["accept", "decline"])
    s.add_argument("--role", required=True)
    s.add_argument("--reason", required=True)
    s = sub.add_parser("build-lexicon")
    s.add_argument("--version")
    s.add_argument("--out")
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("queue")
    s.add_argument("--out")
    return p


COMMANDS = {"list": cmd_list, "show": cmd_show, "decide": cmd_decide, "build-lexicon": cmd_build_lexicon,
            "queue": cmd_queue}


def run(argv, cfg=None, out=sys.stdout):
    """Для тестов и сценария: возвращает результат команды или бросает ReviewError."""
    args = build_parser().parse_args(argv)
    cfg = cfg or load_config(args.config)
    return COMMANDS[args.command](cfg, args, out)


def main(argv=None):
    try:
        run(argv)
    except ReviewError as e:
        print(f"ошибка: {e}", file=sys.stderr)
        sys.exit(e.code)


if __name__ == "__main__":
    main()
