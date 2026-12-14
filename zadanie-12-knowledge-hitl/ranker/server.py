"""Локальный HTTP-сервер модуля (только стандартная библиотека).

Запуск из папки zadanie-12-knowledge-hitl:  python -m ranker.server [--port 8765] [--config config.json]
Остановить: Ctrl+C.

POST /rank       — оценить треки, у каждой карточки источники и предположения (feedback_protocol.md)
POST /feedback   — действие музыканта: select, reject, correct, escalate
GET  /knowledge  — какие знания использует модуль: жанры, словарь и его версия, правило, диапазоны
GET  /events/ID  — что стало с действием музыканта: ждёт, принято или отклонено и почему
GET  /health     — состояние: ready, fallback или error
Сервер слушает адрес из config.json (там 127.0.0.1): это учебный запуск на своём компьютере.
"""
import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .core import DEFAULT_CONFIG, Ranker, append_jsonl, event_status, load_config, log_record

DRAIN_LIMIT = 16_000_000  # тело больше лимита, но меньше этого, вычитываю и выбрасываю, чтобы клиент получил 413


def error_body(code, message):
    return {"status": "invalid_request", "error": code, "message": message}


def make_handler(ranker):
    cfg = ranker.config
    routes = {"/rank": "POST", "/feedback": "POST", "/knowledge": "GET", "/events/": "GET", "/health": "GET"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "ranker/1.1"
        timeout = 30  # клиент, который обещал тело и не прислал, не держит поток сервера бесконечно

        def _send(self, status, body):
            data = json.dumps(body, ensure_ascii=False, indent=1).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self):
            """Возвращает (тело в байтах или None, JSON, ошибка). Ошибка — (код, тело ответа) или None."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0:
                self.close_connection = True
                return None, None, (400, error_body("invalid_json", "неверный заголовок Content-Length"))
            if length > cfg["max_body_bytes"]:
                if length <= DRAIN_LIMIT:
                    left = length
                    while left > 0:
                        chunk = self.rfile.read(min(left, 65536))
                        if not chunk:
                            break
                        left -= len(chunk)
                self.close_connection = True
                return None, None, (413, error_body("body_too_large", f"тело запроса {length} байт, "
                                                                      f"можно не больше {cfg['max_body_bytes']}"))
            raw = self.rfile.read(length)
            try:
                return raw, json.loads(raw.decode("utf-8")), None
            except (UnicodeDecodeError, ValueError, RecursionError):
                # ValueError — это и битый JSON, и целое больше 4300 цифр; RecursionError — слишком глубокая вложенность
                return raw, None, (400, error_body("invalid_json", "тело запроса не JSON в UTF-8"))

        def _route(self, method):
            path = urlsplit(self.path).path
            self.event_id = ""
            if path.startswith("/events/") and len(path) > len("/events/"):
                self.event_id = path[len("/events/"):]
                path = "/events/"
            if path not in routes:
                self._send(404, error_body("not_found", "нет такого адреса"))
                return None
            if routes[path] != method:
                self._send(405, error_body("method_not_allowed", f"{path} принимает только {routes[path]}"))
                return None
            return path

        def _safe(self, method):
            try:
                path = self._route(method)
                if path == "/health":
                    h = ranker.health()
                    self._send(503 if h["status"] == "error" else 200, h)
                elif path == "/knowledge":
                    self._send(200, ranker.knowledge_full())
                elif path == "/events/":
                    self._send(*event_status(cfg, self.event_id))
                elif path == "/feedback":
                    raw, payload, error = self._read_json()
                    status, body, event = (*error, None) if error else ranker.feedback(payload)
                    if event is not None:
                        append_jsonl(cfg["events_file"], event)  # событие пишется до ответа музыканту
                    self._send(status, body)
                elif path == "/rank":
                    raw, payload, error = self._read_json()
                    status, body = error or ranker.rank(payload)
                    append_jsonl(cfg["log_file"], log_record(status, body, raw, payload))
                    self._send(status, body)
            except Exception:  # чего не ожидал — 500 с JSON, а не оборванное соединение
                traceback.print_exc()
                try:
                    self._send(500, {"status": "error", "error": "internal_error",
                                     "message": "внутренняя ошибка модуля, подробности в выводе сервера"})
                except OSError:
                    pass

        def do_GET(self):
            self._safe("GET")

        def do_POST(self):
            self._safe("POST")

        def do_PUT(self):
            self._safe("PUT")

        def do_DELETE(self):
            self._safe("DELETE")

        def do_PATCH(self):
            self._safe("PATCH")

        def do_HEAD(self):
            self._safe("HEAD")

        def do_OPTIONS(self):
            self._safe("OPTIONS")

        def log_message(self, fmt, *args):  # короче стандартного: без адреса клиента
            sys.stderr.write(f"{self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description="Локальный сервер модуля ранжирования треков")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--port", type=int, help="порт (по умолчанию из конфигурации)")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.port:
        cfg["port"] = args.port
    ranker = Ranker(cfg)
    h = ranker.health()
    print(f"модель: {h['status']}" + (f" ({h['model_error']})" if h["model_error"] else ""), flush=True)
    print(f"словарь жанров: {h['genre_lexicon'] or h['lexicon_error']}", flush=True)
    httpd = ThreadingHTTPServer((cfg["host"], cfg["port"]), make_handler(ranker))
    print(f"слушаю http://{cfg['host']}:{cfg['port']}  (POST /rank, POST /feedback, GET /knowledge, GET /events/ID, GET /health). Ctrl+C — стоп",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("остановлен")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
