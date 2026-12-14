"""Запись показа: поднимает сервер отдельным процессом, проходит сценарий из walkthrough.md настоящими HTTP-запросами,
останавливает сервер, повторяет с --simulate-failure и сохраняет всё в results/.

Запуск из папки zadanie-13-alpha:  python -m alpha.record_demo [--pause 3]

Что получается:
  results/walkthrough.json         — каждый запрос и полный ответ сервера;
  results/walkthrough.txt          — то же, что видно в терминале (расшифровка записи);
  results/walkthrough.cast         — запись терминала в формате asciinema v2 с настоящими паузами;
  results/walkthrough_events.jsonl — журнал событий, который сервер записал во время показа;
  results/walkthrough.gif          — анимация той же записи (делает alpha/make_gif.py, если есть Pillow).
Пауза между шагами нужна, чтобы запись можно было читать; сами ответы приходят за доли секунды.
Журналы показа ведутся во временной папке, рабочий runtime/ не трогается.
"""
import argparse
import copy
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from alpha.view import card_lines

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE = os.path.normpath(os.path.join(HERE, "..", "zadanie-12-knowledge-hitl"))
RESULTS = os.path.join(HERE, "results")
WIDTH = 100


class Recorder:
    def __init__(self, pause):
        self.pause = pause
        self.start = time.monotonic()
        self.lines, self.cast, self.calls = [], [], []

    def out(self, text=""):
        for line in str(text).split("\n"):
            print(line, flush=True)
            self.lines.append(line)
            self.cast.append([round(time.monotonic() - self.start, 3), "o", line + "\r\n"])

    def wait(self, k=1.0):
        time.sleep(self.pause * k)

    def call(self, base, method, path, body=None, note=""):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json; charset=utf-8"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                status, resp = r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            status, resp = e.code, json.loads(e.read().decode("utf-8"))
        ms = round((time.monotonic() - t0) * 1000)
        self.calls.append({"n": len(self.calls) + 1, "note": note, "method": method, "path": path,
                           "request": body, "http_status": status, "ms": ms, "response": resp})
        return status, resp


def port_is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Server:
    """Сервер в отдельном процессе, как его запускал бы человек."""

    def __init__(self, port, runtime, simulate=False):
        if not port_is_free(port):
            raise RuntimeError(f"порт {port} занят: остановите сервер, который его держит, и запустите запись снова")
        self.port, self.base = port, f"http://127.0.0.1:{port}"
        cmd = [sys.executable, "-m", "alpha.server", "--port", str(port), "--runtime", runtime]
        if simulate:
            cmd.append("--simulate-failure")
        self.command = "python -m alpha.server --port {}{}".format(port, " --simulate-failure" if simulate else "")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", env=env)
        try:
            self.banner = [self.proc.stdout.readline().rstrip() for _ in range(3)]
            for _ in range(100):  # жду, пока сервер начнёт отвечать
                if self.proc.poll() is not None:
                    raise RuntimeError(f"сервер завершился с кодом {self.proc.returncode}")
                try:
                    with urllib.request.urlopen(self.base + "/health", timeout=1):
                        return
                except urllib.error.HTTPError:
                    return
                except OSError:
                    time.sleep(0.1)
            raise RuntimeError("сервер не поднялся за 10 секунд")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdout.close()


def load_tracks():
    with open(os.path.join(MODULE, "examples", "tracks_example.csv"), encoding="utf-8") as f:
        eazy = [{k: v for k, v in r.items() if k != "track_id"} for r in csv.DictReader(f)]
    with open(os.path.join(MODULE, "examples", "extra_rows.json"), encoding="utf-8") as f:
        extra = json.load(f)
    for rows in extra.values():
        for r in rows:
            r.pop("track_id", None)
    return eazy, extra


def show_cards(rec, body):
    for line in card_lines(body):
        rec.out(line)


def scenario(rec, pause_steps=True):
    eazy, extra = load_tracks()
    tmp = tempfile.mkdtemp(prefix="alpha_demo_")
    protocol = []

    def step(title):
        rec.out("")
        rec.out(f"=== {title}")

    try:
        rec.out("Alpha-демонстратор: музыкант выбирает, какой трек выпускать первым")
        rec.out("Треки — строки набора 1.1 (validation): публичные метаданные Spotify, данных пользователей нет.")
        rec.wait(0.5)

        srv = Server(8765, tmp)
        rec.out(f"$ {srv.command}    (журналы — во временной папке записи)")
        for line in srv.banner:
            rec.out("  " + line)
        try:
            step("1. Сервис готов?")
            st, h = rec.call(srv.base, "GET", "/health", note="health")
            rec.out(f"GET /health -> {st}: {h['status']}, модель {h['model']['name']} {h['model']['model_version']}, "
                    f"словарь жанров {h['genre_lexicon']}, режим {h['mode']}")
            protocol.append(("Готовность", "GET /health", st, f"{h['status']}"))
            rec.wait()

            step("2. Музыкант отправляет 7 своих треков (features_source: in_dataset)")
            st, r = rec.call(srv.base, "POST", "/rank", {"features_source": "in_dataset", "tracks": eazy},
                             note="нормальная выдача")
            rec.out(f"POST /rank -> {st}")
            show_cards(rec, r)
            top = r["results"][0]
            chosen = top["track_name"]
            rec.out(f"  откуда это: жанр — {top['sources']['genre']}; тип записи — {top['sources']['record_type']}; "
                    f"оценка — {top['sources']['score']}")
            rec.out(f"  предупреждение: {r['notice']}")
            ranked = [c for c in r["results"] if c["rank_in_genre"] == 1]
            protocol.append(("Оценка треков", "POST /rank", st,
                             f"{r['outcome']}: 1-е место в жанре — " + ", ".join(c["track_name"] for c in ranked)))
            rec.wait(1.5)

            step(f"3. Музыкант выбирает «{top['track_name']}» для выпуска")
            st, fb = rec.call(srv.base, "POST", "/feedback",
                              {"request_id": r["request_id"], "row_id": top["row_id"], "actor": "musician",
                               "action": "select"}, note="выбор")
            rec.out(f"POST /feedback -> {st}: {fb['status']}, event_id {fb['event_id']}, "
                    f"model_updated {str(fb['model_updated']).lower()}")
            rec.out(f"  {fb['what_changed']}; {fb['next_step']}")
            st2, ev = rec.call(srv.base, "GET", f"/events/{fb['event_id']}", note="подтверждение выбора")
            rec.out(f"GET /events/{fb['event_id']} -> {st2}: {ev['status']} — {ev['meaning']}")
            protocol.append(("Выбор трека", "POST /feedback", st, f"{fb['status']}: выбор сохранён"))
            protocol.append(("Подтверждение", "GET /events/<id>", st2, f"{ev['status']}"))
            rec.wait()

            step("4. Ошибки ввода: пустой список и неверные значения")
            st, e = rec.call(srv.base, "POST", "/rank", {"features_source": "in_dataset", "tracks": []},
                             note="ошибка ввода")
            rec.out(f"POST /rank -> {st}: {e['error']} — {e['message']}")
            protocol.append(("Пустой ввод", "POST /rank", st, f"error: {e['error']}"))
            bad = copy.deepcopy(eazy[:1])
            bad[0]["tempo"] = "быстро"
            bad[0]["loudness"] = 5
            st, e2 = rec.call(srv.base, "POST", "/rank", {"features_source": "in_dataset", "tracks": bad},
                              note="ошибка в полях строки")
            rec.out(f"POST /rank (tempo «быстро», loudness 5) -> {st}: {e2['status']}, outcome {e2['outcome']}")
            for err in e2["rejected"][0]["errors"]:
                rec.out(f"  {err['message']}")
            protocol.append(("Ошибка в полях", "POST /rank", st, f"{e2['outcome']}: " +
                             ", ".join(x["code"] for x in e2["rejected"][0]["errors"])))
            rec.wait()

            step("5. Нет подходящих треков: прислана запись белого шума")
            st, n = rec.call(srv.base, "POST", "/rank", {"features_source": "in_dataset",
                                                         "tracks": extra["white_noise"]}, note="no_matches")
            rec.out(f"POST /rank -> {st}")
            show_cards(rec, n)
            protocol.append(("Нет подходящих", "POST /rank", st, f"{n['outcome']}: {n['rejected'][0]['reason']}"))
            rec.wait()

            step("6. Сравнить не с чем: один трек в жанре")
            st, o = rec.call(srv.base, "POST", "/rank", {"features_source": "in_dataset",
                                                         "tracks": extra["kipelov"][:1]}, note="no_ranking")
            rec.out(f"POST /rank -> {st}")
            show_cards(rec, o)
            protocol.append(("Один трек в жанре", "POST /rank", st, f"{o['outcome']}: оценка есть, места нет"))
            rec.wait()
        finally:
            srv.stop()
            rec.out("")
            rec.out("(сервер остановлен)")

        step("7. Модель недоступна: тот же запрос в резервном режиме")
        srv = Server(8766, tmp, simulate=True)
        rec.out(f"$ {srv.command}    (журналы — во временной папке записи)")
        for line in srv.banner:
            rec.out("  " + line)
        try:
            st, h = rec.call(srv.base, "GET", "/health", note="health в резервном режиме")
            rec.out(f"GET /health -> {st}: {h['status']} — {h['model_error']}")
            st, f = rec.call(srv.base, "POST", "/rank", {"features_source": "in_dataset", "tracks": eazy},
                             note="fallback")
            rec.out(f"POST /rank -> {st}")
            show_cards(rec, f)
            rec.out(f"  model: {f['model']['name']} — {f['model']['reason']}")
            protocol.append(("Резервный режим", "POST /rank", st, f"{f['outcome']}: 7 карточек без порядка"))
            pick = next(c for c in f["results"] if c["track_name"] == chosen)
            st, fb2 = rec.call(srv.base, "POST", "/feedback",
                               {"request_id": f["request_id"], "row_id": pick["row_id"], "actor": "musician",
                                "action": "select"}, note="выбор в резервном режиме")
            rec.out(f"POST /feedback (выбор «{pick['track_name']}») -> {st}: {fb2['status']}, "
                    f"event_id {fb2['event_id']}")
            protocol.append(("Выбор без модели", "POST /feedback", st, f"{fb2['status']}: выбор сохранён"))
            rec.wait()
        finally:
            srv.stop()
            rec.out("")
            rec.out("(сервер остановлен)")

        step("Протокол")
        rec.out(f"  {'шаг':<20} {'путь':<18} {'HTTP':<5} фактический ответ")
        for name, path, st, fact in protocol:
            rec.out(f"  {name:<20} {path:<18} {st:<5} {fact}")
        with open(os.path.join(tmp, "events.jsonl"), encoding="utf-8") as fh:
            events = fh.read()
        n_events = sum(1 for line in events.splitlines() if line.strip())
        rec.out(f"  событий в журнале: {n_events}; длительность записи: {time.monotonic() - rec.start:.0f} с")
        return protocol, events
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def save(rec, protocol, events):
    """Пишет результаты только после того, как весь сценарий прошёл: при сбое старые файлы не подменяются."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "walkthrough_events.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(events)
    with open(os.path.join(RESULTS, "walkthrough.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"protocol": [dict(zip(["step", "path", "http_status", "fact"], p)) for p in protocol],
                   "calls": rec.calls}, f, ensure_ascii=False, indent=1)
        f.write("\n")
    with open(os.path.join(RESULTS, "walkthrough.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rec.lines) + "\n")
    header = {"version": 2, "width": WIDTH + 20, "height": 40, "title": "Alpha-демонстратор, задание 13",
              "env": {"TERM": "xterm-256color", "SHELL": "powershell"}}
    with open(os.path.join(RESULTS, "walkthrough.cast"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        for ev in rec.cast:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description="Записать показ alpha-демонстратора")
    p.add_argument("--pause", type=float, default=8.0, help="пауза между шагами, секунд (0 — без пауз)")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rec = Recorder(args.pause)
    try:
        protocol, events = scenario(rec)
    except RuntimeError as e:
        print(f"запись не сделана: {e}")
        return 1
    save(rec, protocol, events)
    try:
        from alpha.make_gif import make_gif
        make_gif(os.path.join(RESULTS, "walkthrough.cast"), os.path.join(RESULTS, "walkthrough.gif"))
        print("results/walkthrough.gif записан")
    except ImportError:
        print("Pillow не установлен, walkthrough.gif не сделан (запись и расшифровка есть)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
