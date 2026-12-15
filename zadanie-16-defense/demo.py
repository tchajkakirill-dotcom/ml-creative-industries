"""Короткий показ alpha для защиты. Запуск из корня репозитория:  python zadanie-16-defense/demo.py

Что делает (сервер alpha из задания 13 поднимается сам на свободном порту и потом останавливается):
  1. полезное действие — музыкант отправляет таблицу треков и получает порядок внутри жанра. Для показа взяты
     7 треков Eazy-E из примера задания 12, их надо представить своими;
  2. выбирает трек с 1-го места, сервис записывает выбор;
  3. отказ — запись белого шума не оценивается как «не музыка»;
  4. то, что сервер вернул в поле notice на шаге 1. Консольный клиент это поле не печатает
     (находка задания 15, Б1), поэтому показываю его отдельно.

Шаги 1–3 — это ровно то, что печатает консольный клиент python -m alpha.client.
С флагом --save вывод дополнительно пишется в zadanie-16-defense/results/demo_output.txt.
Нужен только Python 3.12, сторонние пакеты не нужны. request_id при каждом запуске свой.
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ALPHA = os.path.join(ROOT, "zadanie-13-alpha")
MODULE = os.path.join(ROOT, "zadanie-12-knowledge-hitl")
TRACKS = os.path.join(MODULE, "examples", "tracks_example.csv")
sys.path.insert(0, ALPHA)

from alpha.record_demo import Server, free_port  # noqa: E402

FIELDS = ["artists", "track_name", "album_name", "track_genre", "danceability", "energy", "key", "loudness", "mode",
          "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
          "time_signature", "explicit"]


def client(port, *args):
    out = subprocess.run([sys.executable, "-m", "alpha.client", "--port", str(port), *args], cwd=ALPHA,
                         capture_output=True, text=True, encoding="utf-8",
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return out.stdout + out.stderr


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def main():
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    runtime = tempfile.mkdtemp()
    noise_csv = os.path.join(runtime, "noise.csv")
    with open(os.path.join(MODULE, "examples", "extra_rows.json"), encoding="utf-8") as f:
        noise = json.load(f)["white_noise"][0]
    with open(noise_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerow(noise)

    srv = Server(free_port(), runtime)
    try:
        say("1. Музыкант отправляет 7 треков (пример задания 12, Eazy-E)")
        say("$ python -m alpha.client rank tracks_example.csv --source in_dataset")
        out = client(srv.port, "rank", TRACKS, "--source", "in_dataset")
        say(out.rstrip())
        rid = re.search(r"request_id (\w+)", out)
        first = re.search(r"^\s+(\d+)\s+.+\s1\s+\d\.\d+\s*$", out, re.M)
        if not rid or not first:
            sys.exit("не нашёл request_id или трек с 1-го места в выводе клиента — формат вывода изменился")
        request_id, first_row = rid.group(1), first.group(1)

        say()
        say("2. Выбирает трек с 1-го места")
        say(f"$ python -m alpha.client select {request_id} {first_row}")
        say(client(srv.port, "select", request_id, first_row).rstrip())

        say()
        say("3. Отказ: запись белого шума")
        say("$ python -m alpha.client rank noise.csv --source in_dataset")
        say(client(srv.port, "rank", noise_csv, "--source", "in_dataset").rstrip())

        say()
        say("4. Поле notice в ответе сервера на шаге 1 (клиент его не печатает, задание 15, Б1)")
        with open(TRACKS, encoding="utf-8-sig", newline="") as f:
            tracks = [{k: v for k, v in r.items() if k != "track_id"} for r in csv.DictReader(f)]
        body = post(srv.port, "/rank", {"features_source": "in_dataset", "tracks": tracks})
        say(f"  mode {body.get('mode')}: {body.get('notice')}")
    finally:
        srv.stop()
        shutil.rmtree(runtime, ignore_errors=True)

    if "--save" in sys.argv:
        os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
        with open(os.path.join(HERE, "results", "demo_output.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
