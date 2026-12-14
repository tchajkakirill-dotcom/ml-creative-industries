"""Тот же модуль без сервера: таблица треков (CSV) или готовый запрос (JSON) -> ответ JSON.

Запуск из папки zadanie-11-module:
    python -m ranker.cli examples/tracks_example.csv --source in_dataset
    python -m ranker.cli запрос.json          (файл с телом запроса, как для POST /rank)
CSV: кодировка UTF-8 или cp1251 (так сохраняет обычный «CSV (разделитель — точка с запятой)» в русском Excel),
разделитель запятая или точка с запятой, лишние столбцы не мешают.
Код выхода: 0 — ответ 200; 1 — ошибка запроса, файла или сервис не готов; 2 — неверные аргументы команды.
"""
import argparse
import csv
import io
import json
import sys

from .core import DEFAULT_CONFIG, FEATURES_SOURCES, Ranker, append_jsonl, load_config, log_record


def read_text(path):
    with open(path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1251")


def read_csv(path):
    text = read_text(path)
    first = text.split("\n", 1)[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))
    return [{k.strip(): v for k, v in r.items() if k is not None} for r in rows]


def fail(code, message):
    print(json.dumps({"status": "invalid_request", "error": code, "message": message}, ensure_ascii=False, indent=1))
    return 1


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Оценить треки модулем без запуска сервера")
    p.add_argument("path", help="CSV с треками или JSON с готовым запросом")
    p.add_argument("--source", choices=sorted(FEATURES_SOURCES),
                   help="откуда признаки (для CSV обязательно)")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--no-log", action="store_true", help="не писать журнал")
    args = p.parse_args(argv)

    try:
        if args.path.lower().endswith(".json"):
            with open(args.path, "rb") as f:
                raw = f.read()
            try:
                payload = json.loads(raw.decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError, RecursionError):
                return fail("invalid_json", "файл не JSON в UTF-8")
        else:
            if not args.source:
                p.error("для CSV укажите --source: " + ", ".join(sorted(FEATURES_SOURCES)))
            payload = {"features_source": args.source, "tracks": read_csv(args.path)}
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    except OSError as e:
        return fail("file_error", f"не получается прочитать файл: {e.strerror or e}")
    except csv.Error as e:
        return fail("invalid_csv", f"CSV не разбирается: {e}")
    except UnicodeDecodeError:
        return fail("invalid_csv", "файл не в UTF-8 и не в cp1251, похоже, это не таблица CSV")

    cfg = load_config(args.config)
    status, body = Ranker(cfg).rank(payload)
    if not args.no_log:
        append_jsonl(cfg["log_file"], log_record(status, body, raw, payload))
    print(json.dumps(body, ensure_ascii=False, indent=1))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
