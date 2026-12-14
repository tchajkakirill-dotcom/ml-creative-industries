"""Консольный клиент для музыканта: отправить таблицу треков, посмотреть выдачу, выбрать трек.

Сервер должен быть запущен (python -m alpha.server). Из папки zadanie-13-alpha:
  python -m alpha.client rank мои_треки.csv --source in_dataset
  python -m alpha.client select <request_id> <номер строки>
  python -m alpha.client status <event_id>

CSV — в формате набора Spotify Tracks (как ../zadanie-12-knowledge-hitl/examples/tracks_example.csv), в UTF-8.
Колонка track_id, если есть, не отправляется.
"""
import argparse
import csv
import json
import sys
import urllib.error
import urllib.request

from .view import card_lines


def call(base, method, path, body=None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m alpha.client", description="Клиент alpha-демонстратора")
    p.add_argument("--port", type=int, default=8765)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("rank", help="оценить треки из CSV")
    s.add_argument("csv")
    s.add_argument("--source", required=True, choices=["in_dataset", "spotify_table", "other_tool", "unknown"],
                   help="откуда признаки треков")
    s.add_argument("--details", action="store_true", help="показать предположения по каждой карточке")
    s = sub.add_parser("select", help="выбрать трек для выпуска")
    s.add_argument("request_id")
    s.add_argument("row_id", type=int)
    s = sub.add_parser("status", help="что стало с действием")
    s.add_argument("event_id")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    base = f"http://127.0.0.1:{args.port}"
    try:
        if args.command == "rank":
            with open(args.csv, encoding="utf-8-sig", newline="") as f:
                tracks = [{k: v for k, v in r.items() if k != "track_id"} for r in csv.DictReader(f)]
            status, body = call(base, "POST", "/rank", {"features_source": args.source, "tracks": tracks})
            if status != 200:
                print(f"ошибка {status}: {body.get('error')} — {body.get('message')}")
                return 1
            print(f"request_id {body['request_id']}")
            print("\n".join(card_lines(body, sources=args.details)))
        elif args.command == "select":
            status, body = call(base, "POST", "/feedback", {"request_id": args.request_id, "row_id": args.row_id,
                                                           "actor": "musician", "action": "select"})
            if status != 200:
                print(f"ошибка {status}: {body.get('error')} — {body.get('message')}")
                return 1
            print(f"{body['status']}: {body['what_changed']}. Номер события {body['event_id']}")
        else:
            status, body = call(base, "GET", f"/events/{args.event_id}")
            if status != 200:
                print(f"ошибка {status}: {body.get('error')} — {body.get('message')}")
                return 1
            print(f"{body['status']}: {body['meaning']}")
    except urllib.error.URLError:
        print(f"сервер не отвечает на {base}: запустите python -m alpha.server")
        return 2
    except OSError as e:
        print(f"файл не читается: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
