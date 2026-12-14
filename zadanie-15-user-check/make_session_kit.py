"""Материалы для сессии: три карточки с настоящей выдачей alpha (задание 13) -> kit/.

Запуск из папки zadanie-15-user-check:  python make_session_kit.py

Скрипт сам поднимает сервер alpha (обычный и с --simulate-failure), отправляет таблицы консольным клиентом
python -m alpha.client и сохраняет вывод как есть: kit/T1.txt ... kit/T3.txt. Если стоит Pillow, рядом
кладёт картинки kit/T1.png ... kit/T3.png, их участнику и показывают. Ничего в выводе не правится:
участник видит ровно то, что напечатал клиент.

T1 — семь треков Eazy-E (пример задания 12), нормальная выдача.
T2 — три трека: обычный (Lund — Broken, chill), трек с жанром, которого модель не знает (phonk),
     и запись белого шума. Строки из cases/limitation_tracks.json задания 14 и examples задания 12.
T3 — те же семь треков, сервер с --simulate-failure: модель недоступна.
request_id в выводе случайный, поэтому при каждом запуске он свой. Карточки в kit/ — те, что показывались
участнику 14.12.2026 (request_id 2724f2c1b3ef, 19b8f5eba62c, 4e644ac96a6b), поэтому без --force скрипт их
не перезаписывает.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = os.path.normpath(os.path.join(HERE, "..", "zadanie-13-alpha"))
MODULE = os.path.normpath(os.path.join(HERE, "..", "zadanie-12-knowledge-hitl"))
CASES = os.path.normpath(os.path.join(HERE, "..", "zadanie-14-model-card", "cases", "limitation_tracks.json"))
KIT = os.path.join(HERE, "kit")
sys.path.insert(0, ALPHA)

from alpha.record_demo import Server, free_port  # noqa: E402

FIELDS = ["artists", "track_name", "album_name", "track_genre", "danceability", "energy", "key", "loudness", "mode",
          "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
          "time_signature", "explicit"]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def client(port, *args):
    out = subprocess.run([sys.executable, "-m", "alpha.client", "--port", str(port), *args], cwd=ALPHA,
                         capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return out.stdout


def t2_rows():
    with open(CASES, encoding="utf-8") as f:
        cases = json.load(f)
    with open(os.path.join(MODULE, "examples", "extra_rows.json"), encoding="utf-8") as f:
        extra = json.load(f)
    lund = cases["lund"][0]
    unknown = dict(cases["linkin"][0], track_genre="phonk")
    return [lund, unknown, extra["white_noise"][0]]


def render(text, path, title):
    from PIL import Image, ImageDraw
    sys.path.insert(0, os.path.join(ALPHA, "alpha"))
    from make_gif import font
    fnt = font()
    lines = [title, ""]
    for line in text.rstrip("\n").split("\n"):  # длинную строку переношу по словам, слова не меняю
        lines += textwrap.wrap(line, 100, subsequent_indent="       ") or [""]
    cw, lh = int(fnt.getlength("M")) + 1, 19
    width = max(len(s) for s in lines) * cw + 40
    img = Image.new("RGB", (width, len(lines) * lh + 30), (24, 26, 33))
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((20, 15 + i * lh), line, font=fnt, fill=(120, 200, 255) if i == 0 else (220, 223, 228))
    img.save(path)


def main():
    if os.path.exists(os.path.join(KIT, "T1.txt")) and "--force" not in sys.argv:
        print("kit/ уже есть: это карточки, показанные участнику. Перезаписать: python make_session_kit.py --force")
        return
    os.makedirs(KIT, exist_ok=True)
    eazy = os.path.join(MODULE, "examples", "tracks_example.csv")
    t2 = os.path.join(KIT, "T2_tracks.csv")
    write_csv(t2, t2_rows())
    runtime = tempfile.mkdtemp()
    texts = {}
    try:
        srv = Server(free_port(), runtime)
        try:
            cmd = "$ python -m alpha.client rank мои_треки.csv --source in_dataset\n"
            texts["T1"] = cmd + client(srv.port, "rank", eazy, "--source", "in_dataset")
            texts["T2"] = cmd + client(srv.port, "rank", t2, "--source", "in_dataset")
        finally:
            srv.stop()
        srv = Server(free_port(), runtime, simulate=True)
        try:
            texts["T3"] = cmd + client(srv.port, "rank", eazy, "--source", "in_dataset")
        finally:
            srv.stop()
    finally:
        shutil.rmtree(runtime, ignore_errors=True)
    titles = {"T1": "Картинка 1. Сервис оценил твои 7 треков",
              "T2": "Картинка 2. Ты отправил 3 трека",
              "T3": "Картинка 3. Ты отправил те же 7 треков ещё раз"}
    for k, text in texts.items():
        with open(os.path.join(KIT, f"{k}.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        try:
            render(text, os.path.join(KIT, f"{k}.png"), titles[k])
        except ImportError:
            print("Pillow не установлен, картинок нет (текст в kit/*.txt)")
            break
        print(f"kit/{k}.txt, kit/{k}.png")


if __name__ == "__main__":
    main()
